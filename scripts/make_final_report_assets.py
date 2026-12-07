"""Build every figure, table and number used in the FINAL report from runs/ (after the one-time test evaluations).

    python scripts/make_final_report_assets.py

Needs: run_baseline.py; eval_model.py --subsets val test for the final Cornell runs; eval_ocid.py;
make_data_figures.py (split_stats.json). Writes docs/final_report/{numbers.tex, fig/*.pdf, tab/*.tex}.
Nothing in the report is typed by hand: the text uses the macros in numbers.tex.
"""
from __future__ import annotations

import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
import make_model_figures as mmf  # noqa: E402
import make_progress_report_assets as pra  # noqa: E402
from eval_model import load_model  # noqa: E402
from grasp.config import get_device, load_config, repo_path  # noqa: E402
from grasp.data.dataset import CachedGraspData, GraspDataset  # noqa: E402
from grasp.postprocess import blur, maps_to_grasps  # noqa: E402

OUT = repo_path("docs/final_report")
FIG, TAB = os.path.join(OUT, "fig"), os.path.join(OUT, "tab")
pra.FIG, pra.TAB = FIG, TAB  # reuse the progress-report figure code, writing here
FINAL = "cornell_rgbd_cosine"
OCID_BEST = "ocid_scratch"  # best on OCID test guided accuracy -- figure only; no choice is made from it
SEEDS = ["cornell_rgbd_cosine", "cornell_rgbd_cosine_s1", "cornell_rgbd_cosine_s2"]


def J(path):
    with open(repo_path(path)) as f:
        return json.load(f)


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}\\%"


def acc_ci(s, bold=False):
    a = f"{100 * s['accuracy']:.1f}"
    a = f"\\textbf{{{a}}}" if bold else a
    return f"{a} \\scriptsize({100 * s['ci95'][0]:.0f}--{100 * s['ci95'][1]:.0f})"


# ------------------------------------------------------------------ tables
def cornell_table(bm, ev, ev_i, seeds_obj, abl):
    """Test accuracy: baseline vs CNN (seed 0 with CI, mean +- std over seeds), and the input ablation."""
    m, sd = 100 * np.mean(seeds_obj), 100 * np.std(seeds_obj)
    L = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
         r"Cornell test acc.\ (\%) & Unseen objects & Unseen images & ms/img \\", r"\midrule",
         f"PCA baseline (no learning) & {acc_ci(bm['objectwise/test'])} & {acc_ci(bm['imagewise/test'])} & "
         f"{bm['objectwise/test']['ms_per_image_median']:.1f}$^c$ \\\\",
         f"Our CNN, RGB-D (final) & {acc_ci(ev['test'])} & {acc_ci(ev_i['test'])} & {ev['timing']['ms_median']:.1f}$^g$ \\\\",
         f"\\quad 3 seeds, mean $\\pm$ std & {m:.1f} $\\pm$ {sd:.1f} & -- & \\\\",
         f"\\quad RGB only & {acc_ci(abl['rgb']['test'])} & -- & \\\\",
         f"\\quad height only & {acc_ci(abl['d']['test'])} & -- & \\\\",
         r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def ocid_table(oc):
    names = [("baseline_pca", "PCA baseline"), (FINAL, "CNN, Cornell only (zero-shot)"),
             ("ocid_scratch", "CNN, OCID only"), ("ocid_ft", "CNN, Cornell $\\rightarrow$ OCID fine-tune")]
    best_g = max(oc[n]["guided"]["target"]["accuracy"] for n, _ in names)
    best_f = max(oc[n]["free"]["any"]["accuracy"] for n, _ in names)
    pl = ["free", "touching", "stacked"]
    L = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
         r" & \multicolumn{4}{c}{Told which object (mask)} & Free choice \\",
         r"\cmidrule(lr){2-5}\cmidrule(l){6-6}",
         r"OCID test acc.\ (\%) & all & free & touch. & stacked & any object \\", r"\midrule"]
    for n, lab in names:
        g, f = oc[n]["guided"], oc[n]["free"]
        L.append(f"{lab} & {acc_ci(g['target'], g['target']['accuracy'] == best_g)} & "
                 + " & ".join(f"{100 * g['by_placement'][p]['accuracy']:.0f}" for p in pl)
                 + f" & {acc_ci(f['any'], f['any']['accuracy'] == best_f)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ figures
def stability_curves(out):
    """Validation accuracy per epoch: constant LR vs cosine decay (why the final config uses cosine)."""
    fig, ax = plt.subplots(figsize=(3.2, 1.25))
    for name, lab, col in (("cornell_rgbd", "constant LR", pra.MUTED), (FINAL, "cosine decay (final)", pra.ORANGE)):
        L = mmf.read_log(repo_path(f"runs/{name}"))
        ax.plot(L["epoch"], 100 * L["val_acc"], color=col, lw=1.3, label=lab)
    ax.set(xlabel="epoch", ylabel="val. acc. (%)", ylim=(40, 100))
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    ax.grid(axis="y", color="#e6e5e0", lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    pra.save(fig, "stability")


def ocid_examples(oc_cfgs, device, n_good=2, n_bad=1):
    """OCID test objects chosen by rule: OCID-trained correct & Cornell-only wrong (random), and an OCID-trained failure."""
    ocfg = load_config(repo_path("configs/data_ocid.yaml"))
    z = np.load(repo_path(ocfg["paths"]["test_cache"]))
    rd = lambda n: list(csv.DictReader(open(repo_path(f"runs/ocid_eval/per_object_{n}_guided.csv"))))  # noqa: E731
    zs, ft = rd(FINAL), rd(OCID_BEST)
    rng = np.random.default_rng(0)
    gain = [i for i in range(len(ft)) if ft[i]["correct_target"] == "True" and zs[i]["correct_target"] == "False"]
    fail = [i for i in range(len(ft)) if ft[i]["correct_target"] == "False"]
    chosen = list(rng.choice(gain, n_good, replace=False)) + list(rng.choice(fail, n_bad, replace=False))
    off = z["rects_target_offsets"] if "rects_target_offsets" in z else z["rect_offsets"]
    R = z["rects_target"] if "rects_target" in z else z["rects"]
    models = {n: load_model(load_config(repo_path(c)), device)[0] for n, c in oc_cfgs.items()}
    fig, axes = plt.subplots(1, 3 * len(chosen), figsize=(7.0, 1.4),
                             gridspec_kw={"width_ratios": [1.0, 1.0, 1.0] * len(chosen)})
    titles = []
    for j, k in enumerate(chosen):
        x = np.concatenate([z["rgb"][k:k + 1].astype(np.float32).transpose(0, 3, 1, 2) / 255 - 0.5, z["depth"][k:k + 1][:, None]], 1)
        ax = axes[3 * j]
        ax.imshow(z["rgb"][k]); ax.contour(z["obj_mask"][k], levels=[0.5], colors=[pra.BLUE], linewidths=0.6)
        for gt in R[off[k]:off[k + 1]]:
            pra.draw_grasp(ax, gt, pra.YELLOW, 0.5, jaws=False)
        for i, (n, col) in enumerate(((FINAL, pra.MUTED), (OCID_BEST, pra.RED))):
            with torch.no_grad():
                o = models[n](torch.from_numpy(x).to(device))
            g = maps_to_grasps(o, mask=torch.from_numpy(z["obj_mask"][k:k + 1]))[0].cpu().numpy()
            pra.draw_grasp(ax, g, col, 0.9)
            axq = axes[3 * j + 1 + i]
            axq.imshow(blur(o[:, 0:1].cpu(), 2.0)[0, 0].numpy(), cmap="Blues", vmin=0, vmax=1)
            axq.contour(z["obj_mask"][k], levels=[0.5], colors=[pra.BLUE], linewidths=0.4)
            pra.clean(axq)
        tag = ("OCID ✓" if ft[k]["correct_target"] == "True" else "OCID ✗") + " · " + \
              ("Cornell ✓" if zs[k]["correct_target"] == "True" else "Cornell ✗")
        titles.append(f"{ft[k]['placement'].replace('ARID10-', '')} object: {tag}")
        pra.clean(ax)
    handles = [plt.Line2D([], [], color=pra.RED, lw=2, label="OCID-trained grasp"),
               plt.Line2D([], [], color=pra.MUTED, lw=2, label="Cornell-only grasp"),
               plt.Line2D([], [], color=pra.YELLOW, lw=1, label="labelled grasps (target)"),
               plt.Line2D([], [], color=pra.BLUE, lw=1, label="target mask")]
    fig.tight_layout(rect=(0, 0.08, 1, 0.9), w_pad=0.1)
    for j, t in enumerate(titles):
        a0, a2 = axes[3 * j].get_position(), axes[3 * j + 2].get_position()
        fig.text((a0.x0 + a2.x1) / 2, a0.y1 + 0.02, t, ha="center", va="bottom", fontsize=6, color=pra.INK)
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04), fontsize=6)
    pra.save(fig, "ocid_examples")
    return {"OcidExamplePlacements": ", ".join(ft[k]["placement"] for k in chosen)}


def main():
    os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    device = get_device()
    cfg = load_config(repo_path(f"configs/{FINAL}.yaml"))
    dcfg = load_config(repo_path(cfg["data_config"]))
    bcfg = load_config(repo_path("configs/baseline.yaml"))
    ecfg, lab = cfg["eval"], dcfg["label_maps"]
    data = CachedGraspData(repo_path(dcfg["paths"]["cache"]))

    pre, ss = J("runs/data_stats/preprocess_log.json"), J("runs/data_stats/split_stats.json")
    bm, mm = J("runs/baseline_pca/metrics.json"), J(f"runs/{FINAL}/metrics.json")
    ev, ev_i = J(f"runs/{FINAL}/eval.json"), J("runs/cornell_rgbd_cosine_imagewise/eval.json")
    seeds = [J(f"runs/{n}/eval.json")["test"]["accuracy"] for n in SEEDS]
    seeds_val = [J(f"runs/{n}/eval.json")["val"]["accuracy"] for n in SEEDS]
    abl = {"rgb": J("runs/cornell_rgb_cosine/eval.json"), "d": J("runs/cornell_d_cosine/eval.json")}
    oc, olog = J("runs/ocid_eval/results.json"), J("runs/data_stats/ocid_log.json")
    ft_m, scr_m = J("runs/ocid_ft/metrics.json"), J("runs/ocid_scratch/metrics.json")
    const_log, cos_log = mmf.read_log(repo_path("runs/cornell_rgbd")), mmf.read_log(repo_path(f"runs/{FINAL}"))

    # figures
    pra.TEASER_MS = f"{ev['timing']['ms_median']:.0f} ms"
    model, _ = load_model(cfg, device)
    val_ds = GraspDataset(data, repo_path(cfg["data"]["split"]), "val", cfg["data"]["channels"], label_cfg=lab)
    test_ds = GraspDataset(data, repo_path(cfg["data"]["split"]), "test", cfg["data"]["channels"], label_cfg=lab)
    val_recs = pra.model_outputs(model, val_ds, device, ecfg, lab)
    good = [r for r in val_recs if r["m"]["correct"] and r["m"]["best_iou_angle_ok"] > 0.5]
    pra.teaser(data, max(good, key=lambda r: (data.depth[r["k"]] > 0.01).sum()), ecfg)  # a validation image
    pra.data_example(data, dcfg, 100)
    test_recs = pra.model_outputs(model, test_ds, device, ecfg, lab)
    fail_info = pra.model_examples(data, bcfg["baseline"], test_recs, ecfg)
    with plt.rc_context({"font.size": 6.5}):
        mmf.architecture(FIG, mm["params"], figsize=(4.9, 1.45), fs=0.88, header=False, name="architecture")
        stability_curves(FIG)
    ox = ocid_examples({FINAL: f"configs/{FINAL}.yaml", OCID_BEST: f"configs/{OCID_BEST}.yaml"}, device)

    # tables
    open(os.path.join(TAB, "data_stats.tex"), "w").write(pra.data_table(ss))
    open(os.path.join(TAB, "cornell.tex"), "w").write(cornell_table(bm, ev, ev_i, seeds, abl))
    open(os.path.join(TAB, "ocid.tex"), "w").write(ocid_table(oc))

    fixes = sum(1 for r in test_recs if r["m"]["correct"] and not r.get("b", False))
    breaks = sum(1 for r in test_recs if not r["m"]["correct"] and r.get("b", False))
    t = olog["test"]
    n = {
        "NImages": pre["images_kept"], "NObjects": pre["objects_kept"], "NRectsRaw": f"{pre['rects']['raw']:,}",
        "NRects": f"{pre['rects']['kept']:,}", "MissingDepthCrop": pct(pre["missing_depth_frac_kept"]["mean"]),
        "MissingDepthCropMax": pct(pre["missing_depth_frac_kept"]["max"], 0),
        "TableInlierMedian": pct(pre["table_plane_inlier_frac"]["median"], 0),
        "BaseObjVal": pct(bm["objectwise/val"]["accuracy"]), "BaseObjTest": pct(bm["objectwise/test"]["accuracy"]),
        "BaseImgTest": pct(bm["imagewise/test"]["accuracy"]),
        "Params": f"{mm['params'] / 1e6:.2f}\\,M", "ParamsExact": f"{mm['params']:,}",
        "BestEpoch": mm["best_epoch"], "Epochs": mm["epochs"], "TrainMin": f"{mm['train_time_s'] / 60:.0f}",
        "EpochSec": f"{np.median(cos_log['time_s']):.0f}",
        "ModelObjVal": pct(ev["val"]["accuracy"]), "ModelObjTest": pct(ev["test"]["accuracy"]),
        "ModelImgVal": pct(ev_i["val"]["accuracy"]), "ModelImgTest": pct(ev_i["test"]["accuracy"]),
        "ModelFailAngle": ev["test"]["failures_angle"], "ModelFailIoU": ev["test"]["failures_iou_only"],
        "ModelMs": f"{ev['timing']['ms_median']:.1f}",
        "SeedMean": pct(np.mean(seeds)), "SeedStd": f"{100 * np.std(seeds):.1f}",
        "SeedValMean": pct(np.mean(seeds_val)),
        "RgbTest": pct(abl["rgb"]["test"]["accuracy"]), "DTest": pct(abl["d"]["test"]["accuracy"]),
        "RgbVal": pct(abl["rgb"]["val"]["accuracy"]), "DVal": pct(abl["d"]["val"]["accuracy"]),
        "ConstLastTenStd": f"{100 * np.std(const_log['val_acc'][-10:]):.1f}",
        "CosLastTenStd": f"{100 * np.std(cos_log['val_acc'][-10:]):.1f}",
        "ConstLastTenMean": pct(np.mean(const_log["val_acc"][-10:])),
        "CosLastTenMean": pct(np.mean(cos_log["val_acc"][-10:])),
        "ConstMinLate": pct(const_log["val_acc"][20:].min(), 0), "CosMinLate": pct(cos_log["val_acc"][20:].min(), 0),
        "OcidScenes": t["scenes"], "OcidFrames": t["frames"], "OcidObjects": f"{t['objects']:,}",
        "OcidRects": f"{t['target_rects']:,}", "OcidObjPerScene": f"{t['objects_per_scene_median']:.0f}",
        "OcidFtScenes": olog["ft_train"]["scenes"], "OcidFtCrops": f"{olog['ft_train']['objects']:,}",
        "OcidValScenes": olog["ft_val"]["scenes"], "OcidValCrops": olog["ft_val"]["objects"],
        "OcidCropPx": f"{t['crop_side_px_median']:.0f}", "CornellMmPx": f"{olog['cornell_ref_mm_per_px']:.2f}",
        "OcidFtBestEpoch": ft_m["best_epoch"], "OcidFtEpochs": ft_m["epochs"], "OcidScrBestEpoch": scr_m["best_epoch"],
        "OcidFtBestVal": pct(ft_m["best_val_acc"]), "OcidScrBestVal": pct(scr_m["best_val_acc"]),
        "FixesBaseline": fixes, "BreaksBaseline": breaks,
    }
    for key, name in (("Base", "baseline_pca"), ("Zs", FINAL), ("Scr", "ocid_scratch"), ("Ft", "ocid_ft")):
        n[f"Ocid{key}Guided"] = pct(oc[name]["guided"]["target"]["accuracy"])
        n[f"Ocid{key}FreeAny"] = pct(oc[name]["free"]["any"]["accuracy"])
        n[f"Ocid{key}FreeTarget"] = pct(oc[name]["free"]["target"]["accuracy"])
        for p in ("free", "touching", "stacked"):
            n[f"Ocid{key}{p.capitalize()}"] = pct(oc[name]["guided"]["by_placement"][p]["accuracy"], 0)
    n.update(fail_info); n.update(ox)
    open(os.path.join(OUT, "numbers.tex"), "w").write(pra.numbers_tex(n).replace("make_progress_report_assets",
                                                                                 "make_final_report_assets"))
    print(json.dumps(n, indent=1))


if __name__ == "__main__":
    main()
