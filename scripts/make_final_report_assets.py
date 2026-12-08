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
import final_figures as ff  # noqa: E402
from eval_model import load_model  # noqa: E402
from grasp.config import get_device, load_config, repo_path  # noqa: E402
from grasp.data.dataset import CachedGraspData, GraspDataset  # noqa: E402
from grasp.postprocess import blur, maps_to_grasps  # noqa: E402
from grasp.baseline import predict as baseline_predict  # noqa: E402
from grasp.data.cornell import list_images, load_corners, load_depth_from_pcd, is_degenerate  # noqa: E402
from grasp.data.labels import draw_label_maps  # noqa: E402
from grasp.data.transforms import Augmenter  # noqa: E402
from grasp.metrics import match_grasp  # noqa: E402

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


JOINT = "joint_rgbd_cosine"


def ocid_table(oc, cornell):
    """OCID test scenes (both protocols, by placement) and Cornell unseen-object test, for every model.
    cornell: name -> {'accuracy', 'ci95'} on the Cornell object-wise test split."""
    names = [("baseline_pca", "PCA baseline"), (FINAL, "CNN, Cornell only"),
             ("ocid_scratch", "CNN, OCID only"), ("ocid_ft", "CNN, Cornell $\\rightarrow$ OCID fine-tune")]
    if JOINT in oc:
        names.append((JOINT, "CNN, Cornell + OCID (joint)"))
    best_g = max(oc[n]["guided"]["target"]["accuracy"] for n, _ in names)
    best_f = max(oc[n]["free"]["any"]["accuracy"] for n, _ in names)
    best_c = max(cornell[n]["accuracy"] for n, _ in names)
    pl = ["free", "touching", "stacked"]
    L = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
         r" & \multicolumn{4}{c}{OCID, told which object (mask)} & OCID, free & Cornell \\",
         r"\cmidrule(lr){2-5}",
         r"Accuracy (\%) & all & free & touch. & stacked & any object & unseen obj. \\", r"\midrule"]
    for n, lab in names:
        g, f = oc[n]["guided"], oc[n]["free"]
        L.append(f"{lab} & {acc_ci(g['target'], g['target']['accuracy'] == best_g)} & "
                 + " & ".join(f"{100 * g['by_placement'][p]['accuracy']:.0f}" for p in pl)
                 + f" & {acc_ci(f['any'], f['any']['accuracy'] == best_f)}"
                 + f" & {acc_ci(cornell[n], cornell[n]['accuracy'] == best_c)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ figures
def cornell_model_examples(data, bcfg, recs, ecfg):
    """Same rule and seed as the progress report: two random 'network right, baseline wrong', one 'network wrong'."""
    rng = np.random.default_rng(0)
    for r in recs:
        r["gb"] = baseline_predict(data.depth[r["k"]], bcfg)["grasp"]
        r["b"] = match_grasp(r["gb"], data.rects(r["k"]))["correct"]
    fixes = [r for r in recs if r["m"]["correct"] and not r["b"]]
    fails = [r for r in recs if not r["m"]["correct"]]
    chosen = [fixes[i] for i in rng.permutation(len(fixes))[:2]] + [fails[i] for i in rng.permutation(len(fails))[:1]]
    ff.model_examples(FIG, data, chosen, ecfg, blur)
    f = chosen[-1]
    return {"FailName": str(data.obj_names[f["k"]]).replace("_", " ").lower(), "FailIoU": f"{f['m']['best_iou']:.2f}",
            "FailAngle": f"{f['m']['min_angle_diff_deg']:.0f}",
            "FailIoUAngleOk": f"{f['m']['best_iou_angle_ok']:.2f}"}


def cornell_data_example(data, dcfg, img_id):
    P = {k: repo_path(v) for k, v in dcfg["paths"].items()}
    prefix = list_images(P["raw"])[img_id]
    k = data.index[img_id]
    corners = [c for c in load_corners(prefix + "cpos.txt") if not is_degenerate(c)]
    x0, y0 = np.load(P["cache"])["crop_xy"][k]
    rgb, h, rects = data.rgb[k], data.depth[k], data.rects(k)
    L = draw_label_maps(rects, h.shape, dcfg["label_maps"]["shrink"], dcfg["label_maps"]["w_scale"])
    rgb_a, _, rects_a = Augmenter(dcfg["augment"])(rgb, h, rects, np.random.default_rng(3))
    ff.data_example(FIG, plt.imread(prefix + "r.png"), load_depth_from_pcd(prefix + ".txt"), corners, (x0, y0),
                    dcfg["crop"]["size_px"], rgb, h, rects, L, rgb_a, rects_a)


def ocid_examples(oc_cfgs, device, good_placements=("free", "stacked"), bad_placement="touching"):
    """OCID test objects chosen by rule, one random object per placement: OCID-trained correct & Cornell-only wrong
    for each of ``good_placements``, and an OCID-trained failure among ``bad_placement`` (the hardest category)."""
    ocfg = load_config(repo_path("configs/data_ocid.yaml"))
    z = np.load(repo_path(ocfg["paths"]["test_cache"]))
    rd = lambda n: list(csv.DictReader(open(repo_path(f"runs/ocid_eval/per_object_{n}_guided.csv"))))  # noqa: E731
    zs, ft = rd(FINAL), rd(OCID_BEST)
    rng = np.random.default_rng(0)
    gain = lambda p: [i for i in range(len(ft)) if ft[i]["placement"] == p  # noqa: E731
                      and ft[i]["correct_target"] == "True" and zs[i]["correct_target"] == "False"]
    fail = [i for i in range(len(ft)) if ft[i]["placement"] == bad_placement and ft[i]["correct_target"] == "False"]
    chosen = [int(rng.choice(gain(p))) for p in good_placements] + [int(rng.choice(fail))]
    off = z["rects_target_offsets"] if "rects_target_offsets" in z else z["rect_offsets"]
    R = z["rects_target"] if "rects_target" in z else z["rects"]
    models = {n: load_model(load_config(repo_path(c)), device)[0] for n, c in oc_cfgs.items()}
    items = []
    for k in chosen:
        x = np.concatenate([z["rgb"][k:k + 1].astype(np.float32).transpose(0, 3, 1, 2) / 255 - 0.5,
                            z["depth"][k:k + 1][:, None]], 1)
        it = {"rgb": z["rgb"][k], "mask": z["obj_mask"][k], "rects": R[off[k]:off[k + 1]]}
        for n, key in ((FINAL, "zs"), (OCID_BEST, "oc")):
            with torch.no_grad():
                o = models[n](torch.from_numpy(x).to(device))
            it[f"g_{key}"] = maps_to_grasps(o, mask=torch.from_numpy(z["obj_mask"][k:k + 1]))[0].cpu().numpy()
            it[f"q_{key}"] = blur(o[:, 0:1].cpu(), 2.0)[0, 0].numpy()
        pl = ft[k]["placement"].replace("ARID10-", "")
        it["title"] = {"free": "Free-standing", "touching": "Touching", "stacked": "Stacked"}.get(pl, pl.capitalize()) + " object"
        it["verdict"] = ("OCID-trained ✓" if ft[k]["correct_target"] == "True" else "OCID-trained ✗") + "   " + \
                        ("Cornell-only ✓" if zs[k]["correct_target"] == "True" else "Cornell-only ✗")
        items.append(it)
    ff.ocid_examples(FIG, items, blur)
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

    # figures (figures4papers style, see final_figures.py)
    ff.apply_style()
    model, _ = load_model(cfg, device)
    val_ds = GraspDataset(data, repo_path(cfg["data"]["split"]), "val", cfg["data"]["channels"], label_cfg=lab)
    test_ds = GraspDataset(data, repo_path(cfg["data"]["split"]), "test", cfg["data"]["channels"], label_cfg=lab)
    val_recs = pra.model_outputs(model, val_ds, device, ecfg, lab)
    good = [r for r in val_recs if r["m"]["correct"] and r["m"]["best_iou_angle_ok"] > 0.5]
    ff.teaser(FIG, data, max(good, key=lambda r: (data.depth[r["k"]] > 0.01).sum()), ecfg,  # a validation image
              f"{ev['timing']['ms_median']:.0f} ms", mm["params"], blur)
    cornell_data_example(data, dcfg, 100)
    test_recs = pra.model_outputs(model, test_ds, device, ecfg, lab)
    fail_info = cornell_model_examples(data, bcfg["baseline"], test_recs, ecfg)
    ff.architecture(FIG, mm["params"])
    ff.stability(FIG, [("constant LR", const_log, ff.GREY), ("cosine decay (final)", cos_log, ff.OURS)])
    ox = ocid_examples({FINAL: f"configs/{FINAL}.yaml", OCID_BEST: f"configs/{OCID_BEST}.yaml"}, device)

    # tables
    open(os.path.join(TAB, "data_stats.tex"), "w").write(pra.data_table(ss))
    open(os.path.join(TAB, "cornell.tex"), "w").write(cornell_table(bm, ev, ev_i, seeds, abl))
    cornell_x = {"baseline_pca": bm["objectwise/test"], FINAL: ev["test"]}
    for nm in ("ocid_scratch", "ocid_ft", JOINT):
        f_ = repo_path(f"runs/{nm}/cornell_test_eval.json")
        if os.path.exists(f_):
            cornell_x[nm] = J(f_)["objectwise"]
    open(os.path.join(TAB, "ocid.tex"), "w").write(ocid_table(oc, cornell_x))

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
    xd = J("runs/ocid_scratch/cornell_test_eval.json")  # OCID-trained model on Cornell test (never seen)
    n["OcidOnCornellObj"] = pct(xd["objectwise"]["accuracy"])
    n["OcidOnCornellObjCI"] = f"{100 * xd['objectwise']['ci95'][0]:.0f}--{100 * xd['objectwise']['ci95'][1]:.0f}"
    n["OcidOnCornellImg"] = pct(xd["imagewise"]["accuracy"])
    n["FtOnCornellObj"] = pct(J("runs/ocid_ft/cornell_test_eval.json")["objectwise"]["accuracy"])
    if JOINT in oc:
        xj = J(f"runs/{JOINT}/cornell_test_eval.json")
        n["JointOnCornellObj"] = pct(xj["objectwise"]["accuracy"])
        n["JointOcidGuided"] = pct(oc[JOINT]["guided"]["target"]["accuracy"])
        n["JointOcidFreeAny"] = pct(oc[JOINT]["free"]["any"]["accuracy"])
    n.update(fail_info); n.update(ox)
    open(os.path.join(OUT, "numbers.tex"), "w").write(pra.numbers_tex(n).replace("make_progress_report_assets",
                                                                                 "make_final_report_assets"))
    print(json.dumps(n, indent=1))


if __name__ == "__main__":
    main()
