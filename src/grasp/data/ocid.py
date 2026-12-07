"""OCID-Grasp (Ainetter & Fraundorfer, 2021, on OCID by Suchi et al., 2019): the never-seen test set.

Only used for the final evaluation -- never for training, model selection or tuning.

Layout (``OCID_grasp.zip`` from the authors' TU Graz share)::

    <ARID10|ARID20>/<table|floor>/<top|bottom>/[<box|curved|...>/]<seqXX>/
        pcd/<frame>.pcd          640x480 organised XYZRGBA+label, binary, metres, camera frame
        rgb/<frame>.png          640x480 RGB
        Annotations/<frame>.txt  grasp rectangles, 4 corner lines "x y" each (Cornell format)
        labels.txt               class of the k-th object added to the sequence (instance label k)
    data_split/validation_0.txt  "<seq dir>,<frame>.png" per line

Each sample is one *object* in a cluttered scene: its grasps are those whose centre pixel lies on its
instance mask; the crop is processed like Cornell (``grasp.data.cornell.preprocess_image``) except that
the crop side is scaled so it covers the same metric area as a Cornell crop.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import cv2
import numpy as np

from .depth import fit_table_plane, inpaint_depth
from .labels import corners_to_rect, is_degenerate

H_RAW, W_RAW = 480, 640
PCD_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgba", "<u4"), ("label", "<u4")])


def read_pcd(path: str) -> np.ndarray:
    """Organised (480, 640) structured array with x, y, z (metres, NaN = missing), rgba, label."""
    with open(path, "rb") as f:
        raw = f.read()
    i = raw.index(b"DATA binary\n") + len(b"DATA binary\n")
    return np.frombuffer(raw[i:i + H_RAW * W_RAW * PCD_DTYPE.itemsize], dtype=PCD_DTYPE).reshape(H_RAW, W_RAW)


def metres_per_pixel(xyz: np.ndarray) -> float:
    """Median distance between horizontally adjacent valid points (scene scale, label-free)."""
    d = np.linalg.norm(xyz[:, 1:] - xyz[:, :-1], axis=-1)
    d = d[np.isfinite(d) & (d > 0) & (d < 0.01)]
    return float(np.median(d))


def load_corners(path: str) -> list[np.ndarray]:
    vals = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) == 2:
                vals.append([float(p[0]), float(p[1])])
    vals = np.array(vals, dtype=np.float64).reshape(-1, 2)
    # OCID lists the corners starting one corner later than Cornell: its edge p1->p2 (not p0->p1) is the
    # gripper opening (checked visually on OCID training frames: p1->p2 spans thin markers). Roll to Cornell order.
    return [np.roll(vals[4 * i: 4 * i + 4], -1, axis=0) for i in range(len(vals) // 4)]


def assign_instance(label: np.ndarray, x: float, y: float, r: int = 3) -> int:
    """Instance under the grasp centre (most common non-zero label in a (2r+1)^2 window; 0 = none)."""
    xi, yi = int(round(x)), int(round(y))
    win = label[max(0, yi - r):yi + r + 1, max(0, xi - r):xi + r + 1].ravel()
    win = win[win > 0]
    if win.size == 0:
        return 0
    v, c = np.unique(win, return_counts=True)
    return int(v[np.argmax(c)])


def placement(seq_dir: str, instance: int) -> str:
    """ARID20 builds each scene in order: objects 1-9 free, 10-16 touching, 17-20 stacked (README).
    ARID10 is grouped by object type instead."""
    parts = seq_dir.split("/")
    if parts[0] == "ARID20":
        return "free" if instance <= 9 else "touching" if instance <= 16 else "stacked"
    return "ARID10-" + parts[3]


@dataclass
class OcidSample:
    sample_id: int
    status: str
    seq_dir: str = ""
    frame: str = ""
    instance: int = 0
    class_id: int = 0
    rgb: np.ndarray | None = None
    depth: np.ndarray | None = None
    holes: np.ndarray | None = None
    obj_mask: np.ndarray | None = None     # (224, 224) bool instance mask of the target object
    rects: np.ndarray | None = None        # target object's grasps, 224-px coordinates
    rects_any: np.ndarray | None = None    # every labelled grasp whose centre is in the crop
    crop: tuple[int, int, int] = (0, 0, 0)  # x0, y0, side in raw pixels
    missing_frac: float = 0.0
    table_inliers: float = float("nan")
    n_objects: int = 0
    counts: dict = field(default_factory=dict)


def preprocess_frame(root: str, seq_dir: str, frame: str, cfg: dict, ref_mpp: float, first_id: int) -> list[OcidSample]:
    """All object samples of one OCID frame (``frame`` without extension)."""
    d = os.path.join(root, seq_dir)
    pcd_dir = os.path.join(d, "pcd") if os.path.isdir(os.path.join(d, "pcd")) else os.path.join(d, "pd")  # typo in 1 seq
    pcd = read_pcd(os.path.join(pcd_dir, frame + ".pcd"))
    with open(os.path.join(d, "labels.txt")) as f:
        classes = [int(c) for c in f.read().strip().split(",") if c.strip()]
    xyz = np.stack([pcd["x"], pcd["y"], pcd["z"]], axis=-1).astype(np.float64)
    label = pcd["label"].astype(np.int64)
    missing = ~np.isfinite(xyz).all(-1)
    S = int(np.clip(round(cfg["crop"]["size_px"] * ref_mpp / metres_per_pixel(xyz)), 160, H_RAW))
    OUT, min_size = cfg["crop"]["out_px"], cfg["labels"]["min_rect_size_px"]

    corners = [c for c in load_corners(os.path.join(d, "Annotations", frame + ".txt")) if not is_degenerate(c, min_size)]
    if not corners:
        return []
    inst = np.array([assign_instance(label, *c.mean(axis=0)) for c in corners])
    rgb_full = cv2.cvtColor(cv2.imread(os.path.join(d, "rgb", frame + ".png"), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    n_objects = len([k for k in np.unique(label) if 0 < k <= len(classes)])

    # Table plane: fitted to the crop (as for Cornell) or, by default for OCID, to the whole frame -- in
    # cluttered crops the largest plane is often a box face, not the table (checked on OCID *training* frames).
    t = cfg["depth"].get("table_fit", {})
    frame_plane = None
    if cfg["depth"].get("plane_region", "crop") == "frame":
        frame_plane = fit_table_plane(xyz[~missing], np.zeros(3), t.get("thresh_m", 0.005), t.get("iters", 300),
                                      seed=first_id)

    out = []
    for j, k in enumerate(sorted(set(inst.tolist()) - {0})):
        sid = first_id + j
        base = dict(seq_dir=seq_dir, frame=frame, instance=k, n_objects=n_objects,
                    class_id=classes[k - 1] if k <= len(classes) else 0)
        if k > len(classes):  # stray label value not in labels.txt
            out.append(OcidSample(sid, "unknown_instance", **base)); continue
        good = [c for c, i in zip(corners, inst) if i == k]
        centre = np.mean([c.mean(axis=0) for c in good], axis=0)
        x0 = int(np.clip(round(centre[0] - S / 2), 0, W_RAW - S))
        y0 = int(np.clip(round(centre[1] - S / 2), 0, H_RAW - S))
        inside = lambda c: np.all((c[:, 0] >= x0) & (c[:, 0] < x0 + S) & (c[:, 1] >= y0) & (c[:, 1] < y0 + S))
        if not all(inside(c) for c in good):
            if cfg["crop"]["outside_policy"] == "drop_image":
                out.append(OcidSample(sid, "rect_outside_crop", **base)); continue
            good = [c for c in good if inside(c)]
        m_crop = missing[y0:y0 + S, x0:x0 + S]
        missing_frac = float(m_crop.mean())
        if missing_frac > cfg["crop"]["max_missing_depth"]:
            out.append(OcidSample(sid, "missing_depth", missing_frac=missing_frac, **base)); continue

        # Height above the RANSAC table plane fitted to the crop's points (camera at the origin).
        if frame_plane is not None:
            n, dd, inl = frame_plane
        else:
            pts = xyz[y0:y0 + S, x0:x0 + S][~m_crop]
            n, dd, inl = fit_table_plane(pts, np.zeros(3), t.get("thresh_m", 0.005), t.get("iters", 300), seed=sid)
        h = np.where(missing, 0.0, np.nan_to_num(xyz) @ n + dd).astype(np.float32)
        pad = 10
        ya, yb, xa, xb = max(0, y0 - pad), min(H_RAW, y0 + S + pad), max(0, x0 - pad), min(W_RAW, x0 + S + pad)
        filled = inpaint_depth(h[ya:yb, xa:xb], missing[ya:yb, xa:xb], cfg["depth"]["inpaint_radius_px"])
        d_crop = filled[y0 - ya:y0 - ya + S, x0 - xa:x0 - xa + S]

        rgb = cv2.resize(rgb_full[y0:y0 + S, x0:x0 + S], (OUT, OUT), interpolation=cv2.INTER_AREA)
        d_out = np.clip(cv2.resize(d_crop, (OUT, OUT), interpolation=cv2.INTER_AREA),
                        -cfg["depth"]["clip"], cfg["depth"]["clip"]).astype(np.float32)
        holes = cv2.resize(m_crop.astype(np.uint8), (OUT, OUT), interpolation=cv2.INTER_NEAREST).astype(bool)
        obj_mask = cv2.resize((label[y0:y0 + S, x0:x0 + S] == k).astype(np.uint8), (OUT, OUT),
                              interpolation=cv2.INTER_NEAREST).astype(bool)

        def to_crop(cs):
            r = np.stack([corners_to_rect(c) for c in cs]).astype(np.float64)
            r[:, 0], r[:, 1] = (r[:, 0] - x0) * OUT / S, (r[:, 1] - y0) * OUT / S
            r[:, 3:5] *= OUT / S
            return r.astype(np.float32)

        any_in = [c for c in corners if x0 <= c[:, 0].mean() < x0 + S and y0 <= c[:, 1].mean() < y0 + S]
        out.append(OcidSample(sid, "ok", rgb=rgb, depth=d_out, holes=holes, obj_mask=obj_mask, rects=to_crop(good),
                              rects_any=to_crop(any_in), crop=(x0, y0, S), missing_frac=missing_frac,
                              table_inliers=float(inl), **base))
    return out
