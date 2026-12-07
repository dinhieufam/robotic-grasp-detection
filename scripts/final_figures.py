"""Figures of the FINAL report, in the figures4papers house style (github.com/ChenLiu-1996/figures4papers).

Style rules taken from that repository's ``scientific-figure-making`` skill:
  * Arial/Helvetica, frameless legends, no top/right spines, vector PDF with embedded TrueType text;
  * one semantic palette -- blue = our network, red = the baseline / the contrast, gold = highlight (labels),
    greens/neutrals for supporting content -- used identically in every figure;
  * consistency over embellishment: same font sizes, line widths and colour roles across panels.
Every figure is drawn at its printed width (text width 5.5 in), so 7 pt in matplotlib is 7 pt on paper.

Called from make_final_report_assets.py; nothing here selects data -- the callers pass the chosen samples.
"""
from __future__ import annotations

import os

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from grasp.data.labels import rect_to_corners

# ----------------------------------------------------------------------------------------------- style
PALETTE = {
    "blue_main": "#0F4D92", "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE", "green_2": "#AADCA9", "green_3": "#8BCF8B",
    "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
    "neutral": "#CFCECE", "highlight": "#FFD700", "teal": "#42949E", "violet": "#9A4D8E",
}
INK, GREY, DARK = "#272727", "#767676", "#4D4D4D"
OURS, OURS_2, BASE, LABEL = PALETTE["blue_main"], PALETTE["blue_secondary"], PALETTE["red_strong"], PALETTE["highlight"]
TEXT_W = 5.5  # in, \textwidth of the APS360 template
FS, FS_S = 7.0, 6.0  # body / small font size (pt, printed)

CM_Q = LinearSegmentedColormap.from_list("q", ["#FFFFFF", "#B9D0EA", OURS_2, OURS])
CM_H = LinearSegmentedColormap.from_list("h", ["#FFFFFF", PALETTE["green_1"], PALETTE["green_3"], PALETTE["teal"]])
CM_W = LinearSegmentedColormap.from_list("w", ["#FFFFFF", "#D7B7D2", PALETTE["violet"], "#5E2A56"])
CM_DEPTH = LinearSegmentedColormap.from_list("d", ["#F4F4F4", "#A9A9A9", DARK])
CM_ANG = plt.get_cmap("twilight").copy()  # angle is cyclic: needs a cyclic map
for _cm in (CM_Q, CM_H, CM_W, CM_ANG):
    _cm.set_bad("white")


def apply_style():
    plt.rcParams.update({
        "font.family": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": FS, "axes.titlesize": FS,
        "axes.labelsize": FS, "xtick.labelsize": FS_S, "ytick.labelsize": FS_S, "legend.fontsize": FS_S,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "axes.titlepad": 2.5,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300,
        "mathtext.fontset": "custom", "mathtext.it": "Arial:italic", "mathtext.rm": "Arial",
    })


def save(fig, out_dir, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.01, facecolor="white")
    plt.close(fig)


def frame(ax, colour=PALETTE["neutral"]):
    """Image panel: no ticks, thin light-grey frame so white-background panels read as panels."""
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color(colour); sp.set_linewidth(0.5)


def halo(w, colour="white"):
    return [pe.Stroke(linewidth=w, foreground=colour), pe.Normal()]


def draw_grasp(ax, r, colour, lw=1.0, label=False):
    """Grasp rectangle. Predictions: thin box + thick jaws, white halo. Labels: thin gold box, dark halo."""
    c = rect_to_corners(r)
    if label:
        ax.add_patch(Polygon(c, closed=True, fill=False, ec=LABEL, lw=0.55 * lw, path_effects=halo(1.3 * lw, DARK)))
        return
    ax.add_patch(Polygon(c, closed=True, fill=False, ec=colour, lw=0.7 * lw, path_effects=halo(1.9 * lw)))
    for a, b in ((1, 2), (3, 0)):
        ax.plot(c[[a, b], 0], c[[a, b], 1], color=colour, lw=2.0 * lw, solid_capstyle="butt",
                path_effects=halo(3.2 * lw))


def mark(ax, x, y, ms=6):
    ax.plot(x, y, "+", color="white", ms=ms, mew=1.3, path_effects=halo(2.6, INK))


def zoom(ax, pts, minhalf=40):
    lo, hi = pts.min(0), pts.max(0)
    c = (lo + hi) / 2
    half = min(112, max(minhalf, 0.6 * max(hi - lo)))
    ax.set_xlim(c[0] - half, c[0] + half); ax.set_ylim(c[1] + half, c[1] - half)


def legend_handles(items):
    """items: (label, colour, kind) with kind in {'pred', 'label', 'line', 'patch'}."""
    h = []
    for lab, col, kind in items:
        if kind == "label":
            h.append(plt.Line2D([], [], color=col, lw=1.0, label=lab, path_effects=halo(2.0, DARK)))
        elif kind == "patch":
            h.append(Rectangle((0, 0), 1, 1, fc=col, ec="none", label=lab))
        else:
            h.append(plt.Line2D([], [], color=col, lw=2.4 if kind == "pred" else 1.0, label=lab))
    return h


def arrow(fig, x0, x1, y):
    fig.add_artist(FancyArrowPatch((x0, y), (x1, y), transform=fig.transFigure, arrowstyle="-|>",
                                   mutation_scale=7, color=DARK, lw=0.9, shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------------------------------------- figures
def teaser(out_dir, data, rec, ecfg, ms_text, n_params, blur):
    """Fig. 1: RGB + height -> CNN -> Q / angle / width -> grasp, one row at text width."""
    k, o, g = rec["k"], rec["out"], rec["g"]
    q = blur(o[None, 0:1], ecfg["q_sigma"])[0, 0].numpy()
    ang = np.rad2deg(0.5 * np.arctan2(o[2].numpy(), o[1].numpy()))
    p, gap, a, cnn = 0.655, 0.05, 0.25, 0.64  # inches: panel, gap, arrow slot, CNN box
    H, top = 1.12, 0.40  # figure height; band above the panels for group + panel titles
    fig = plt.figure(figsize=(TEXT_W, H))
    xs, x = {}, 0.0
    for key, w in (("rgb", p), ("_", gap), ("h", p), ("a1", a), ("cnn", cnn), ("a2", a), ("q", p), ("_", gap),
                   ("ang", p), ("_", gap), ("w", p), ("a3", a), ("g", p)):
        xs[key] = (x, w); x += w
    s = TEXT_W / x  # stretch to exactly the text width
    yb, ph = 0.02, p * s / H
    ax_of = {}

    def add(key, img, title, **kw):
        x0, w = xs[key]
        ax = fig.add_axes([x0 * s / TEXT_W, yb, w * s / TEXT_W, ph]); ax.imshow(img, **kw)
        ax.set_title(title, fontsize=FS_S + 0.5, color=INK); frame(ax); ax_of[key] = ax
        return ax

    hmax = max(1, np.percentile(data.depth[k], 99.5) * 100)
    add("rgb", data.rgb[k], "RGB")
    add("h", data.depth[k] * 100, "height", cmap=CM_H, vmin=0, vmax=hmax)
    add("q", q, "quality $Q$", cmap=CM_Q, vmin=0, vmax=1)
    add("ang", np.ma.masked_where(q < 0.1, ang), "angle $\\theta$", cmap=CM_ANG, vmin=-90, vmax=90)
    wmap = o[3].numpy()
    add("w", np.ma.masked_where(q < 0.1, wmap), "width $W$", cmap=CM_W, vmin=0, vmax=1.05 * wmap[q >= 0.1].max())
    add("g", data.rgb[k], "best grasp")
    ys_, xs_ = np.nonzero(q > 0.1)
    pts = np.concatenate([np.stack([xs_, ys_], 1)] + [rect_to_corners(gt) for gt in data.rects(k)])
    for ax in ax_of.values():
        zoom(ax, pts, 50)
    mark(ax_of["q"], g[0], g[1])
    for gt in data.rects(k):
        draw_grasp(ax_of["g"], gt, LABEL, 0.8, label=True)
    draw_grasp(ax_of["g"], g, OURS, 0.85)

    # CNN block
    x0, w = xs["cnn"]
    axc = fig.add_axes([x0 * s / TEXT_W, yb, w * s / TEXT_W, ph]); axc.axis("off"); axc.set_xlim(0, 1); axc.set_ylim(0, 1)
    axc.add_patch(FancyBboxPatch((0.04, 0.08), 0.92, 0.84, boxstyle="round,pad=0,rounding_size=0.1", fc=OURS,
                                 ec=INK, lw=0.6))
    axc.text(0.5, 0.64, "CNN", ha="center", va="center", color="white", fontsize=FS + 1, weight="bold")
    axc.text(0.5, 0.34, f"{n_params / 1e6:.1f} M params\n{ms_text} / image", ha="center", va="center",
             color="white", fontsize=FS_S, linespacing=1.25)
    ymid = yb + ph / 2
    for key in ("a1", "a2", "a3"):
        x0, w = xs[key]
        arrow(fig, (x0 + 0.03) * s / TEXT_W, (x0 + w - 0.03) * s / TEXT_W, ymid)

    # group headers with a rule underneath
    yh = yb + ph + 0.20 / H
    for k0, k1, t in (("rgb", "h", "Input: RGB-D, 224×224"), ("q", "w", "Output: per-pixel maps"), ("g", "g", "Grasp")):
        xa, xb = xs[k0][0] * s / TEXT_W, (xs[k1][0] + xs[k1][1]) * s / TEXT_W
        fig.text((xa + xb) / 2, yh + 0.035 / H, t, ha="center", va="bottom", fontsize=FS, weight="bold")
        fig.add_artist(plt.Line2D([xa + 0.004, xb - 0.004], [yh, yh], transform=fig.transFigure, color=INK, lw=0.6))
    save(fig, out_dir, "teaser")


def data_example(out_dir, rgb_raw, depth_raw, corners, crop_xy, S, rgb, h, rects, L, rgb_a, rects_a):
    """Fig. 2: raw -> cleaned -> label maps -> augmented, one row."""
    fig, axes = plt.subplots(1, 7, figsize=(TEXT_W, 0.93), gridspec_kw={"width_ratios": [4 / 3, 4 / 3, 1, 1, 1, 1, 1],
                                                                          "wspace": 0.05})
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.82)
    ax = axes[0]; ax.imshow(rgb_raw)
    for c in corners:
        ax.add_patch(Polygon(c, closed=True, fill=False, ec=LABEL, lw=0.4, path_effects=halo(1.0, DARK)))
    ax.add_patch(Rectangle(crop_xy, S, S, fill=False, ec="white", lw=0.9, ls=(0, (3, 2)), path_effects=halo(1.6, DARK)))
    cm = CM_DEPTH.copy(); cm.set_bad(BASE)
    axes[1].imshow(np.ma.masked_where(depth_raw == 0, depth_raw), cmap=cm)
    axes[2].imshow(rgb)
    for r in rects:
        draw_grasp(axes[2], r, LABEL, 0.8, label=True)
    axes[3].imshow(h * 100, cmap=CM_H, vmin=0, vmax=max(1, np.percentile(h, 99.5) * 100))
    axes[4].imshow(L[0], cmap=CM_Q, vmin=0, vmax=1)
    axes[5].imshow(np.ma.masked_where(L[0] == 0, np.rad2deg(0.5 * np.arctan2(L[2], L[1]))), cmap=CM_ANG, vmin=-90, vmax=90)
    axes[6].imshow(rgb_a)
    for r in rects_a:
        draw_grasp(axes[6], r, LABEL, 0.8, label=True)
    for a_, t in zip(axes, ["(a) raw RGB", "(b) raw depth", "(c) crop", "(d) height", "(e) $Q$ target",
                            "(f) $\\theta$ target", "(g) augmented"]):
        a_.set_title(t, fontsize=FS_S + 0.5); frame(a_)
    save(fig, out_dir, "data_example")


def architecture(out_dir, n_params):
    """Fig. 3 (beside Table 1, 0.57 of the text width)."""
    W, H = 0.57 * TEXT_W, 1.28
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 41); ax.axis("off")
    enc, mid, dec = OURS_2, OURS, PALETTE["green_3"]
    # (label, sublabel, x, width, height, colour, text colour)
    blocks = [("input", "4×224²", 0.5, 6.5, 22, PALETTE["neutral"], INK),
              ("enc1", "32×112²", 10, 6.5, 17, enc, "white"), ("enc2", "64×56²", 19.5, 6.5, 12.5, enc, "white"),
              ("enc3", "128×28²", 29, 6.5, 8.5, enc, "white"), ("5×Res", "128×28²", 38.5, 9, 8.5, mid, "white"),
              ("dec1", "64×56²", 50.5, 6.5, 12.5, dec, INK), ("dec2", "32×112²", 60, 6.5, 17, dec, INK),
              ("dec3", "32×224²", 69.5, 6.5, 22, dec, INK)]
    yb = 7.5
    for lab, sub, x, w, h, col, tc in blocks:
        ax.add_patch(FancyBboxPatch((x, yb), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc=col, ec=INK, lw=0.5))
        ax.text(x + w / 2, yb + h / 2, lab, ha="center", va="center", color=tc, fontsize=6.2, weight="bold",
                rotation=90 if lab != "5×Res" else 0)
        ax.text(x + w / 2, yb - 1.0, sub, ha="center", va="top", color=DARK, fontsize=5.2)
    for (_, _, x0, w0, *_), (_, _, x1, *_) in zip(blocks[:-1], blocks[1:]):
        ax.add_artist(FancyArrowPatch((x0 + w0 + 0.3, yb + 3), (x1 - 0.3, yb + 3), arrowstyle="-|>", mutation_scale=5,
                                      color=DARK, lw=0.6, shrinkA=0, shrinkB=0))
    for src, dst in ((2, 6), (1, 7)):  # U-Net skips: enc2 -> dec2, enc1 -> dec3
        xs_, ws_, hs_ = blocks[src][2], blocks[src][3], blocks[src][4]
        xd, hd = blocks[dst][2], blocks[dst][4]
        ax.add_artist(FancyArrowPatch((xs_ + ws_ / 2, yb + hs_ + 0.4), (xd + 0.8, yb + hd + 0.4),
                                      connectionstyle="arc3,rad=-0.28", arrowstyle="-|>", mutation_scale=5,
                                      color=BASE, lw=0.8, ls=(0, (3, 1.5))))
    ax.text(42.5, 39.3, "skip connections (concatenate)", color=BASE, fontsize=5.4, ha="center", va="center")
    heads = [("$Q$", "sigmoid"), ("cos 2$\\theta$", "tanh"), ("sin 2$\\theta$", "tanh"), ("$W$", "sigmoid")]
    xd, wd, hd = blocks[-1][2], blocks[-1][3], blocks[-1][4]
    for i, (hname, act) in enumerate(heads):
        y = yb + hd - 4.2 - i * 6.0
        ax.add_patch(FancyBboxPatch((81, y), 19, 4.6, boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec=INK,
                                    lw=0.5))
        ax.text(90.5, y + 2.3, f"{hname} ({act})", ha="center", va="center", fontsize=5.2, color=INK)
        ax.add_artist(FancyArrowPatch((xd + wd + 0.3, yb + hd / 2), (80.7, y + 2.3), arrowstyle="-|>",
                                      mutation_scale=4, color=DARK, lw=0.45, shrinkA=0, shrinkB=0))
    ax.text(90.5, yb - 1.0, "1×1 conv heads\n224×224 each", ha="center", va="top", fontsize=5.2, color=DARK,
            linespacing=1.1)
    save(fig, out_dir, "architecture")


def model_examples(out_dir, data, recs, ecfg, blur):
    """Fig. 6: three Cornell test images (chosen by the caller), each RGB + grasps and the Q map."""
    n = len(recs)
    fig, axes = plt.subplots(1, 2 * n, figsize=(TEXT_W, 1.22), gridspec_kw={"wspace": 0.04})
    fig.subplots_adjust(left=0, right=1, bottom=0.17, top=0.80)
    for i, r in enumerate(recs):
        k, o = r["k"], r["out"]
        q = blur(o[None, 0:1], ecfg["q_sigma"])[0, 0].numpy()
        ax, axq = axes[2 * i], axes[2 * i + 1]
        ax.imshow(data.rgb[k])
        for gt in data.rects(k):
            draw_grasp(ax, gt, LABEL, 0.8, label=True)
        draw_grasp(ax, r["gb"], BASE, 0.75)
        draw_grasp(ax, r["g"], OURS, 0.85)
        axq.imshow(q, cmap=CM_Q, vmin=0, vmax=1); mark(axq, r["g"][0], r["g"][1], 5)
        pts = np.concatenate([rect_to_corners(gt) for gt in data.rects(k)] + [rect_to_corners(r["g"])])
        for a_ in (ax, axq):
            zoom(a_, pts, 45); frame(a_)
        axq.text(0.04, 0.04, "$Q$", transform=axq.transAxes, fontsize=FS_S, color=OURS, ha="left", va="bottom")
        p0, p1 = ax.get_position(), axq.get_position()
        name = str(data.obj_names[k]).replace("_", " ")
        verdict = ("CNN ✓" if r["m"]["correct"] else "CNN ✗") + "   " + ("baseline ✓" if r["b"] else "baseline ✗")
        fig.text((p0.x0 + p1.x1) / 2, p0.y1 + 0.10, name, ha="center", va="bottom", fontsize=FS, weight="bold")
        fig.text((p0.x0 + p1.x1) / 2, p0.y1 + 0.02, verdict, ha="center", va="bottom", fontsize=FS_S, color=DARK)
    fig.legend(handles=legend_handles([("CNN grasp", OURS, "pred"), ("baseline grasp", BASE, "pred"),
                                       ("labelled grasps", LABEL, "label")]),
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), handlelength=1.6, columnspacing=1.6)
    save(fig, out_dir, "model_examples")


def ocid_examples(out_dir, items, blur):
    """Fig. 7: OCID test objects; each: input (mask, labels, both grasps), Q of Cornell-only, Q of OCID-trained.
    items: dicts with rgb, mask, rects, g_zs, g_oc, q_zs, q_oc, title, verdict."""
    n = len(items)
    fig, axes = plt.subplots(1, 3 * n, figsize=(TEXT_W, 1.22), gridspec_kw={"wspace": 0.03})
    fig.subplots_adjust(left=0, right=1, bottom=0.25, top=0.75)
    for j, it in enumerate(items):
        ax, aqz, aqo = axes[3 * j:3 * j + 3]
        ax.imshow(it["rgb"])
        ax.contour(it["mask"], levels=[0.5], colors=["white"], linewidths=0.7, linestyles="dashed")
        for gt in it["rects"]:
            draw_grasp(ax, gt, LABEL, 0.7, label=True)
        draw_grasp(ax, it["g_zs"], BASE, 0.7)
        draw_grasp(ax, it["g_oc"], OURS, 0.8)
        for axq, qm, lab, col in ((aqz, it["q_zs"], "Cornell-only", BASE), (aqo, it["q_oc"], "OCID-trained", OURS)):
            axq.imshow(qm, cmap=CM_Q, vmin=0, vmax=1)
            axq.contour(it["mask"], levels=[0.5], colors=[DARK], linewidths=0.45, linestyles="dashed")
            axq.text(0.5, -0.03, f"$Q$ {lab}", transform=axq.transAxes, ha="center", va="top", fontsize=5.4, color=col)
        ax.text(0.5, -0.03, "input", transform=ax.transAxes, ha="center", va="top", fontsize=5.4, color=DARK)
        for a_ in (ax, aqz, aqo):
            frame(a_)
        p0, p2 = ax.get_position(), aqo.get_position()
        xm = (p0.x0 + p2.x1) / 2
        fig.text(xm, p0.y1 + 0.13, it["title"], ha="center", va="bottom", fontsize=FS, weight="bold")
        fig.text(xm, p0.y1 + 0.03, it["verdict"], ha="center", va="bottom", fontsize=FS_S, color=DARK)
    fig.legend(handles=legend_handles([("OCID-trained grasp", OURS, "pred"), ("Cornell-only grasp", BASE, "pred"),
                                       ("labelled grasps (target)", LABEL, "label")])
               + [plt.Line2D([], [], color=DARK, lw=0.8, ls="--", label="target mask")],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.05), handlelength=1.6, columnspacing=1.4)
    save(fig, out_dir, "ocid_examples")


def stability(out_dir, logs):
    """Validation accuracy per epoch, constant LR vs cosine decay. logs: [(label, log, colour)]."""
    fig, ax = plt.subplots(figsize=(2.7, 1.25))
    for lab, L, col in logs:
        ax.plot(L["epoch"], 100 * L["val_acc"], color=col, lw=1.3, label=lab)
    ax.set(xlabel="epoch", ylabel="val. accuracy (%)", ylim=(40, 100))
    ax.legend(loc="lower right")
    fig.tight_layout(pad=0.3)
    save(fig, out_dir, "stability")
