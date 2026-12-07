"""Merge the Cornell cache with the OCID fine-tune cache (train + val scenes only) for one joint model.

    python scripts/make_joint_cache.py

Neither test set enters: Cornell test images stay out of the split file; OCID test scenes live in another cache.
OCID ids are offset by 10^8 so they cannot collide with Cornell ids. Writes data/joint/joint_224.npz and
data/splits/joint.json (train = Cornell object-wise train + OCID train scenes; val = both validation sets).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from grasp.config import repo_path  # noqa: E402

OFF = 10 ** 8
c = np.load(repo_path("data/cornell/cache/cornell_224.npz"))
o = np.load(repo_path("data/ocid/cache/ocid_ft_224.npz"))
os.makedirs(repo_path("data/joint"), exist_ok=True)
np.savez(repo_path("data/joint/joint_224.npz"),
         rgb=np.concatenate([c["rgb"], o["rgb"]]), depth=np.concatenate([c["depth"], o["depth"]]),
         holes=np.concatenate([c["holes"], o["holes"]]),
         rects=np.concatenate([c["rects"], o["rects"]]),
         rect_offsets=np.concatenate([c["rect_offsets"], c["rect_offsets"][-1] + o["rect_offsets"][1:]]),
         img_ids=np.concatenate([c["img_ids"], o["img_ids"] + OFF]),
         obj_ids=np.concatenate([c["obj_ids"], o["obj_ids"] + OFF]),
         obj_names=np.concatenate([c["obj_names"].astype("<U66"), o["obj_names"]]))
cs = json.load(open(repo_path("data/splits/cornell_objectwise.json")))
os_ = json.load(open(repo_path("data/splits/ocid_ft.json")))
split = {s: list(map(int, cs[s])) + [int(i) + OFF for i in os_[s]] for s in ("train", "val")}
split["test"] = []
assert not set(cs["test"]) & set(split["train"] + split["val"])
json.dump(split, open(repo_path("data/splits/joint.json"), "w"))
print({k: len(v) for k, v in split.items()})
