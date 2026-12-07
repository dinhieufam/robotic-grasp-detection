"""Preprocess OCID-Grasp with a split by SCENE (sequence) into fine-tune / validation / held-out test caches.

    python scripts/preprocess_ocid.py --config configs/data_ocid.yaml [--workers 6]

OCID's official train/validation files share all their scenes (each scene is photographed as objects are
added one by one), so we split by sequence instead, stratified by subset/location/view. Every sequence whose
frames were looked at while developing this script (the first 60 frames of training_0.txt and the first 6 of
validation_0.txt) is forced out of the test split.

Outputs
    data/ocid/cache/ocid_test_224.npz   every object of every annotated frame of the TEST scenes (never used
                                        for training, selection or tuning); targets = that object's grasps,
                                        plus rects_any (all grasps in the crop) and the object's mask
    data/ocid/cache/ocid_ft_224.npz     fine-tune + val scenes, <= ``ft_objects_per_frame`` objects per frame;
                                        ``rects`` = ALL grasps in the crop (a training image has many objects)
    data/splits/ocid_scenes.json        sequences per split; data/splits/ocid_ft.json {train, val} sample ids;
    data/splits/ocid_test.json          {test} sample ids;  runs/data_stats/ocid_log.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from grasp.config import load_config, repo_path  # noqa: E402
from grasp.data.cornell import list_images, load_points_from_pcd  # noqa: E402
from grasp.data.ocid import metres_per_pixel, placement, preprocess_frame  # noqa: E402

_ARGS = None
DEV_SEEN = [("training_0.txt", 60), ("validation_0.txt", 6)]


def _init(a):
    global _ARGS
    _ARGS = a


def _work(item):
    """Process one frame; for fine-tune frames keep a seeded random subset of its objects."""
    i, seq_dir, frame, role = item
    root, cfg, ref_mpp, k_ft = _ARGS
    samples = [s for s in preprocess_frame(root, seq_dir, frame, cfg, ref_mpp, first_id=1000 * i) if s.status == "ok"]
    if role != "test" and len(samples) > k_ft:
        keep = np.random.default_rng(i).choice(len(samples), k_ft, replace=False)
        samples = [samples[j] for j in sorted(keep)]
    for s in samples:
        s.role = role
    return samples


def cornell_mpp(raw_dir: str, n: int = 100) -> float:
    """Median metres/pixel of Cornell scenes (from the organised point clouds; label-free)."""
    vals = []
    for prefix in list(list_images(raw_dir).values())[:: max(1, 885 // n)]:
        xyz, pix = load_points_from_pcd(prefix + ".txt")
        g = np.full((480, 640, 3), np.nan)
        g[pix[:, 1], pix[:, 0]] = xyz
        vals.append(metres_per_pixel(g))
    return float(np.median(vals))


def scene_split(seqs: list[str], fractions, seed: int, forced_train: set[str]) -> dict[str, str]:
    """Sequence -> train/val/test, stratified by '<subset>/<location>/<view>'."""
    groups: dict[str, list[str]] = {}
    for s in sorted(seqs):
        groups.setdefault("/".join(s.split("/")[:3]), []).append(s)
    rng = np.random.default_rng(seed)
    role = {}
    for g, members in sorted(groups.items()):
        members = list(members)
        rng.shuffle(members)
        n_test = int(round(fractions[2] * len(members)))
        n_val = max(1, int(round(fractions[1] * len(members))))
        free = [m for m in members if m not in forced_train]
        test = free[:n_test]
        val = [m for m in members if m not in test][:n_val]
        for m in members:
            role[m] = "test" if m in test else "val" if m in val else "train"
    for m in forced_train:  # forced sequences never reach test; keep them in train/val as assigned
        assert role[m] != "test"
    return role


def write_cache(path, samples, rect_key):
    offs = lambda key: np.concatenate([[0], np.cumsum([len(getattr(s, key)) for s in samples])]).astype(np.int64)
    np.savez(path,
             rgb=np.stack([s.rgb for s in samples]), depth=np.stack([s.depth for s in samples]),
             holes=np.stack([s.holes for s in samples]), obj_mask=np.stack([s.obj_mask for s in samples]),
             rects=np.concatenate([getattr(s, rect_key) for s in samples]), rect_offsets=offs(rect_key),
             rects_target=np.concatenate([s.rects for s in samples]), rects_target_offsets=offs("rects"),
             rects_any=np.concatenate([s.rects_any for s in samples]), rects_any_offsets=offs("rects_any"),
             img_ids=np.array([s.sample_id for s in samples]), obj_ids=np.array([s.class_id for s in samples]),
             obj_names=np.array([f"{s.seq_dir}/{s.frame}#{s.instance}" for s in samples]),
             placement=np.array([placement(s.seq_dir, s.instance) for s in samples]),
             n_objects=np.array([s.n_objects for s in samples]), crop=np.array([s.crop for s in samples]),
             missing_frac=np.array([s.missing_frac for s in samples]),
             table_inliers=np.array([s.table_inliers for s in samples]), depth_mode=np.array("table"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_ocid.yaml")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N frames")
    args = ap.parse_args()
    cfg = load_config(repo_path(args.config))
    P = {k: repo_path(v) for k, v in cfg["paths"].items()}
    S = cfg["scene_split"]

    frames, seen_seqs = [], set()
    for fname in ["training_0.txt", "validation_0.txt"]:
        with open(os.path.join(P["root"], "data_split", fname)) as f:
            lines = [line.strip().split(",") for line in f if line.strip()]
        frames += lines
        n_seen = dict(DEV_SEEN).get(fname, 0)
        seen_seqs |= {s for s, _ in lines[:n_seen]}
    frames = sorted(set(map(tuple, frames)))
    role = scene_split(sorted({s for s, _ in frames}), S["fractions"], S["seed"], seen_seqs)
    items = [(i, s, fr[:-4], role[s]) for i, (s, fr) in enumerate(frames)][: args.limit or None]
    n_role = {r: sum(1 for v in role.values() if v == r) for r in ["train", "val", "test"]}
    print(f"{len(frames)} annotated frames, {len(role)} scenes -> {n_role}; {len(seen_seqs)} dev-seen scenes kept out of test")

    ref = cornell_mpp(P["cornell_raw"])
    print(f"Cornell reference scale {ref * 1000:.3f} mm/px")
    t0 = time.time()
    with Pool(args.workers, initializer=_init, initargs=((P["root"], cfg, ref, S["ft_objects_per_frame"]),)) as pool:
        samples = [s for lst in pool.imap(_work, items, chunksize=2) for s in lst]
    print(f"processed in {time.time() - t0:.0f}s")

    test = [s for s in samples if s.role == "test"]
    ft = [s for s in samples if s.role != "test"]
    os.makedirs(os.path.dirname(P["test_cache"]), exist_ok=True)
    write_cache(P["test_cache"], test, "rects")          # evaluation: target-object grasps
    write_cache(P["ft_cache"], ft, "rects_any")          # fine-tuning: every grasp in the crop is a positive
    os.makedirs(P["splits_dir"], exist_ok=True)
    with open(os.path.join(P["splits_dir"], "ocid_scenes.json"), "w") as f:
        json.dump({r: sorted(k for k, v in role.items() if v == r) for r in ["train", "val", "test"]}
                  | {"seed": S["seed"], "fractions": S["fractions"], "dev_seen_forced_out_of_test": sorted(seen_seqs)},
                  f, indent=1)
    with open(os.path.join(P["splits_dir"], "ocid_test.json"), "w") as f:
        json.dump({"test": sorted(int(s.sample_id) for s in test)}, f)
    with open(os.path.join(P["splits_dir"], "ocid_ft.json"), "w") as f:
        json.dump({r: sorted(int(s.sample_id) for s in ft if s.role == r) for r in ["train", "val"]}, f)

    def stats(ss):
        pl = [placement(s.seq_dir, s.instance) for s in ss]
        return {"frames": len({(s.seq_dir, s.frame) for s in ss}), "objects": len(ss),
                "scenes": len({s.seq_dir for s in ss}),
                "target_rects": int(sum(len(s.rects) for s in ss)),
                "objects_per_scene_median": float(np.median([s.n_objects for s in ss])),
                "crop_side_px_median": float(np.median([s.crop[2] for s in ss])),
                "table_inliers_median": float(np.median([s.table_inliers for s in ss])),
                "placement": {k: pl.count(k) for k in sorted(set(pl))}}
    log = {"cornell_ref_mm_per_px": ref * 1000, "scenes": n_role,
           "test": stats(test), "ft_train": stats([s for s in ft if s.role == "train"]),
           "ft_val": stats([s for s in ft if s.role == "val"])}
    os.makedirs(P["stats_dir"], exist_ok=True)
    with open(os.path.join(P["stats_dir"], "ocid_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
