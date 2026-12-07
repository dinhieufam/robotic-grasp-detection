"""Evaluate a model trained on one dataset on the Cornell TEST splits (never used to train or tune it). Run once.

    python scripts/eval_cross_dataset.py --config configs/ocid_scratch.yaml

The OCID-trained network has never seen a Cornell image; Cornell's test splits were never used for any decision.
Inputs are compatible by construction (same height-above-table channel, same 1.65 mm/px scale, same label maps).
Writes runs/<name>/cornell_test_eval.json and per-image CSVs.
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
from grasp.config import device_name, get_device, load_config, repo_path  # noqa: E402
from grasp.data.dataset import CachedGraspData, GraspDataset  # noqa: E402
from grasp.evaluate import wilson_ci  # noqa: E402
from grasp.metrics import match_grasp  # noqa: E402
from grasp.postprocess import maps_to_grasps  # noqa: E402

SPLITS = {"objectwise": "data/splits/cornell_objectwise.json", "imagewise": "data/splits/cornell_imagewise.json"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cornell-data", default="configs/data_cornell.yaml")
    args = ap.parse_args()
    cfg = load_config(repo_path(args.config))
    dcfg = load_config(repo_path(args.cornell_data))
    ecfg, lab = cfg["eval"], dcfg["label_maps"]
    device = get_device()
    model, _ = load_model(cfg, device)
    data = CachedGraspData(repo_path(dcfg["paths"]["cache"]))
    out_dir = repo_path(f"runs/{cfg['name']}")
    res = {"model": cfg["name"], "device": device_name(device)}
    for split_name, split in SPLITS.items():
        ds = GraspDataset(data, repo_path(split), "test", cfg["data"]["channels"], label_cfg=lab)
        rows = []
        with torch.no_grad():
            for i in range(len(ds)):
                s, k = ds[i], ds.rows[i]
                o = model(s["x"][None].to(device))
                g = maps_to_grasps(o, ecfg["q_sigma"], ecfg["ang_sigma"], ecfg["w_sigma"], lab["w_scale"],
                                   ecfg["jaw_ratio"])[0].cpu().numpy()
                m = match_grasp(g, data.rects(k), ecfg["angle_thresh_deg"], ecfg["iou_thresh"])
                rows.append({"img_id": int(data.img_ids[k]) if hasattr(data, "img_ids") else int(k),
                             "object": str(data.obj_names[k]), "correct": m["correct"],
                             "min_angle_diff_deg": m["min_angle_diff_deg"], "best_iou": m["best_iou"]})
        c = np.array([r["correct"] for r in rows])
        lo, hi = wilson_ci(int(c.sum()), len(c))
        res[split_name] = {"n": len(c), "accuracy": float(c.mean()), "ci95": [lo, hi],
                           "failures_angle": int(sum((not r["correct"]) and r["min_angle_diff_deg"] > 30 for r in rows))}
        with open(os.path.join(out_dir, f"cornell_test_{split_name}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        print(f"{cfg['name']} on Cornell {split_name} test: {c.mean():.3f} [{lo:.3f}, {hi:.3f}] (n={len(c)})")
    with open(os.path.join(out_dir, "cornell_test_eval.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
