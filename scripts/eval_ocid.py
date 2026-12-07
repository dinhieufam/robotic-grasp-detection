"""Evaluate the PCA baseline and trained models on the never-seen OCID-Grasp test set. Run ONCE, at the end.

    python scripts/eval_ocid.py --configs configs/<final>.yaml [more configs ...]

Two protocols per object crop (OCID scenes hold ~13 objects; Cornell training images hold one):
    guided  the method is told which object to pick (OCID instance mask): the CNN takes the arg-max of Q
            inside the mask, the baseline runs PCA on the mask. Correct if it matches a labelled grasp of
            that object. (Headline: the object-specific question Cornell asks.)
    free    no mask; the method picks one grasp anywhere in the crop. Correct if it matches a labelled grasp
            of ANY object in the crop (clutter clearing); its target-object score is reported too.
Writes runs/ocid_eval/{results.json, per_object_<name>.csv}.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from eval_model import load_model  # noqa: E402
from grasp.baseline import pca_grasp, predict as baseline_predict  # noqa: E402
from grasp.config import device_name, get_device, load_config, repo_path  # noqa: E402
from grasp.data.dataset import CHANNELS  # noqa: E402
from grasp.evaluate import wilson_ci  # noqa: E402
from grasp.metrics import match_grasp  # noqa: E402
from grasp.postprocess import maps_to_grasps  # noqa: E402


def summarise(correct: np.ndarray) -> dict:
    lo, hi = wilson_ci(int(correct.sum()), len(correct))
    return {"n": int(len(correct)), "accuracy": float(correct.mean()), "ci95": [lo, hi]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True, help="trained model configs")
    ap.add_argument("--baseline", default="configs/baseline.yaml")
    ap.add_argument("--data", default="configs/data_ocid.yaml")
    ap.add_argument("--out", default="runs/ocid_eval")
    args = ap.parse_args()

    ocfg = load_config(repo_path(args.data))
    z = np.load(repo_path(ocfg["paths"]["test_cache"]))
    off, offa = z["rect_offsets"], z["rects_any_offsets"]
    N = len(z["img_ids"])
    rects = [z["rects"][off[k]:off[k + 1]] for k in range(N)]
    rects_any = [z["rects_any"][offa[k]:offa[k + 1]] for k in range(N)]
    placement = z["placement"].astype(str)
    out_dir = repo_path(args.out)
    os.makedirs(out_dir, exist_ok=True)
    device = get_device()

    masks = z["obj_mask"]
    predictors = {}
    bcfg = load_config(repo_path(args.baseline))
    b = bcfg["baseline"]

    def run_baseline():
        free = np.stack([baseline_predict(z["depth"][k], b)["grasp"] for k in range(N)])
        guided = np.stack([pca_grasp(masks[k], b["margin_px"], b["max_w_px"], b["jaw_ratio"])[0]
                           if masks[k].sum() >= 3 else free[k] for k in range(N)])
        return {"free": free, "guided": guided}
    predictors["baseline_pca"] = (run_baseline, bcfg["eval"])
    for cpath in args.configs:
        cfg = load_config(repo_path(cpath))

        def run(cfg=cfg):
            model, _ = load_model(cfg, device)
            ecfg, w_scale = cfg["eval"], ocfg["label_maps"]["w_scale"]
            ch = list(CHANNELS[cfg["data"]["channels"]])
            out = {"free": [], "guided": []}
            with torch.no_grad():
                for s in range(0, N, 32):
                    rgb = z["rgb"][s:s + 32].astype(np.float32).transpose(0, 3, 1, 2) / 255.0 - 0.5
                    x = np.concatenate([rgb, z["depth"][s:s + 32][:, None]], axis=1)[:, ch]
                    o = model(torch.from_numpy(np.ascontiguousarray(x)).to(device))
                    for mode, m in [("free", None), ("guided", torch.from_numpy(masks[s:s + 32]))]:
                        out[mode].append(maps_to_grasps(o, ecfg["q_sigma"], ecfg["ang_sigma"], ecfg["w_sigma"],
                                                        w_scale, ecfg["jaw_ratio"], mask=m).cpu().numpy())
            return {k: np.concatenate(v) for k, v in out.items()}
        predictors[cfg["name"]] = (run, cfg["eval"])

    results = {"n_objects": N, "device": device_name(device)}
    for name, (fn, ecfg) in predictors.items():
        preds = fn()
        res = {}
        for mode, g in preds.items():
            rows = []
            for k in range(N):
                mt = match_grasp(g[k], rects[k], ecfg["angle_thresh_deg"], ecfg["iou_thresh"])
                ma = match_grasp(g[k], rects_any[k], ecfg["angle_thresh_deg"], ecfg["iou_thresh"])
                rows.append({"sample_id": int(z["img_ids"][k]), "object": str(z["obj_names"][k]),
                             "class_id": int(z["obj_ids"][k]), "placement": placement[k],
                             "n_objects": int(z["n_objects"][k]), "x": g[k][0], "y": g[k][1], "theta": g[k][2],
                             "w": g[k][3], "correct_target": mt["correct"], "correct_any": ma["correct"],
                             "min_angle_diff_deg": mt["min_angle_diff_deg"], "best_iou": mt["best_iou"]})
            ct = np.array([r["correct_target"] for r in rows])
            ca = np.array([r["correct_any"] for r in rows])
            res[mode] = {"target": summarise(ct), "any": summarise(ca),
                         "target_failures_angle": int(sum((not r["correct_target"]) and r["min_angle_diff_deg"] > 30
                                                          for r in rows)),
                         "by_placement": {p: summarise(ct[placement == p]) for p in sorted(set(placement))}}
            with open(os.path.join(out_dir, f"per_object_{name}_{mode}.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            r = res[mode]
            print(f"{name:24s} {mode:6s} target {r['target']['accuracy']:.3f} [{r['target']['ci95'][0]:.3f}, "
                  f"{r['target']['ci95'][1]:.3f}]  any {r['any']['accuracy']:.3f}  "
                  + "  ".join(f"{p} {v['accuracy']:.2f}" for p, v in r["by_placement"].items()))
        results[name] = res
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("->", out_dir)


if __name__ == "__main__":
    main()
