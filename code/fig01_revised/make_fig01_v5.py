#!/usr/bin/env python3
"""Rebuild the Figure 1 vector plate and review images, in this directory.

Run with the uv-managed geo Python. Dependencies: numpy, scipy, matplotlib,
Pillow. The only input file needed is fig01_v4_before.png for the comparison.
All coordinates are schematic. No model output or manuscript is loaded.
"""
import sys
import os
from pathlib import Path
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
CACHE = TemporaryDirectory(dir=ROOT, prefix=".fig1-")
for key in ("TMPDIR", "XDG_CACHE_HOME", "MPLCONFIGDIR"):
    if not (os.environ.get(key) and Path(os.environ[key]).resolve().is_relative_to(ROOT)):
        os.environ[key] = CACHE.name
os.environ["SOURCE_DATE_EPOCH"] = "1797811200"

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb, to_hex
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import Polygon
from matplotlib.transforms import Bbox
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator

# V4 style and physical dimensions. Layout coordinates are millimetres
# from the upper left corner. No automatic layout or rescaling on export.
W, H = 168., 124.
INK, GREY, LIGHT = "#182630", "#5F6B73", "#D8E0E4"
BLUE, RED, GREEN = "#0072B2", "#D55E00", "#009E73"
BASEMENT, COVER = "#C3E3F3", "#F9D5BA"
DASH = (0, (3.4, 2.3))
X0, X1 = 71.5, 164.
BASE = np.array([71.5, 50.5, 29.5])  # oldest first
BED = np.array([4.2, 5.7, 7.2])
RIDGES = BASE - BED + .79
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8.3, "text.color": INK, "pdf.fonttype": 42,
    "ps.fonttype": 42, "savefig.facecolor": "white",
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "lines.dash_capstyle": "butt", "path.simplify": False,
    "savefig.bbox": None,
})


def tint(col, weight, background="white"):
    return to_hex(weight*np.array(to_rgb(col)) + (1-weight)*np.array(to_rgb(background)))


def label(ax, x, y, s, size=8.3, *, bold=False, color=INK, ha="center", angle=0):
    return ax.text(x, y, s, va="center", ha=ha, fontsize=size, color=color,
                   weight="bold" if bold else "normal", rotation=angle, zorder=16)


def line(ax, x, y, color=INK, lw=.8, style="-", z=8):
    ax.plot(x, y, lw=lw, color=color, linestyle=style, zorder=z)


def arrow(ax, start, end, *, control=None, color=INK, lw=.85, head=1.65):
    """Straight or quadratic vector, with a head of fixed physical length."""
    a, b = np.array(start), np.array(end)
    m = (a+b)/2 if control is None else np.array(control)
    unit = (b-m)/np.linalg.norm(b-m)
    side = np.array([-unit[1], unit[0]])*head*.445
    neck = b-unit*head
    t = np.linspace(0, 1, 65)[:, None]
    pts = (1-t)**2*a + 2*(1-t)*t*m + t**2*(neck+unit*.2)
    line(ax, *pts.T, color, lw, z=10)
    ax.add_patch(Polygon([neck+side, b, neck-side], fc=color, ec="none", zorder=11))


def heading(ax, x, y, s):
    label(ax, x, y, s, 9.6, bold=True, ha="left")


def key(ax, y, text, end, left, style=DASH, lw=.9):
    line(ax, [left, left+6.8], [y]*2, GREY, lw, style)
    label(ax, end, y, text, 8.2, ha="right")


# Same analytic functions, sampling grid, peak widths and weights as V4.
X = np.linspace(0., 1., 601)


def peak(c, sigma):
    return np.exp(-.5*((X-c)/sigma)**2)


def distributions(ax):
    heading(ax, 4, 6.1, "(a)  Detrital zircon age spectra")
    left, right = 14.5, 65.
    xp = left+(right-left)*X
    arrow(ax, (9., RIDGES[0]), (9., 12.2), lw=1.05, head=2.05)
    label(ax, 5.1, 40.3, "Up-section", 8.5, angle=90)
    areas = []
    for y, f in zip(RIDGES, [.25, .50, .75]):
        a, b = (1-f)*peak(.24, .065), f*peak(.76, .065)
        areas.append((a+b).sum())
        for v, face in [(a, COVER), (b, BASEMENT)]:
            ax.fill_between(xp, y, y-14.4*v, color=face, lw=0, zorder=1)
        line(ax, xp, np.where(a+b > .004, y-14.4*(a+b), np.nan), lw=1.)
        line(ax, [left, right], [y]*2, GREY, .58, z=9)
    assert np.ptp(areas) < 1e-10
    for c, word, col in [(.24, "Younger", RED), (.76, "Older", BLUE)]:
        label(ax, left+(right-left)*c, 73.0, word, 8.3, bold=True, color=col)


def section_geometry():
    """Heights in drawing units above a common local datum, never elevations."""
    x = np.linspace(0, X1-X0, 1851)
    def smooth(nodes):
        return PchipInterpolator(*np.array(nodes).T)(x)
    contact = smooth([(0, .9), (12, 1.35), (24, 2.8), (34, 4.8),
                      (42, 5.0), (57, 8.7), (64, 9.3), (82, 6.2), (92.5, 5.7)])
    floor = smooth([(0, 1.4), (10, 1.8), (16, 2.9), (22, 4.5),
                    (26, 6.0), (28, 7.0), (92.5, 7.5)])
    beds = [smooth([(0, h), (9, h+.09), (17, h+.37), (23, h+.67),
                    (29, h+.83), (92.5, h+.83)]) for h in (2.7, *BED)]
    # Extend the depocentre up the mountain front. Onlap follows from the
    # intersection of each bed with the substrate, never a floating polygon.
    def land(nodes):
        xp, yp = np.array(nodes).T
        z = np.interp(x, xp, yp)
        # Small correlated breaks on slopes, at the same locations each time.
        detail = (.19*np.sin(1.47*x)+.092*np.sin(3.08*x)+.042*np.cos(5.2*x))
        return np.where(x < 28, floor, z+detail*np.clip((x-28)/4, 0, 1))
    early = land([(28,7), (32,9.1), (35,9.3), (38.5,12.3), (40,11.65),
                  (44,14.4), (46,13.65), (50,16.25), (51.8,15.95), (54,17.5),
                  (57,15.65), (61,14.45), (63,15.5), (65,15.2), (70,18.35),
                  (71.8,17.4), (75,14.6), (77,14.95), (80,13.1), (83,12.7),
                  (87.5,15.8), (90,14.85), (92.5,13.7)])
    middle = land([(28,7), (32,8.6), (36,8.45), (42,11.85), (44,11.25),
                   (49,14.3), (51,13.1), (55,11.7), (57,10.5), (60,8.05),
                   (63,7.3), (66,7.95), (68,7.8), (70,8.3), (73,10.7), (76,11.85),
                   (79,11.15), (82,10.15), (87,11.9), (89,11.6), (92.5,10.4)])
    late = land([(28,7), (32,8.38), (35,7.58), (39,8.55), (43,9.7),
                 (45,8.95), (49,6.85), (53,6.5), (56,7.3), (58,6.8),
                 (62,5.7), (65,6.4), (69,5.85), (73,6.55), (76,6.15),
                 (78,6.35), (81,8.65), (85,9.9), (87,9.05), (90,8.3), (92.5,8.4)])
    surfaces = (early, middle, late)
    assert np.all(early >= middle) and np.all(middle >= late)
    early_n, mid_n, late_n = [np.count_nonzero(g < contact) for g in surfaces]
    assert 0 == early_n < mid_n < late_n
    assert all(np.count_nonzero(np.diff(g < contact)) == 2 for g in surfaces[1:])
    return x, contact, beds, surfaces


def ornaments(ax, x, base, lower, upper, volcanic, clear):
    """Sparse staggered chevrons and crosses. Keep whole marks off boundaries."""
    strokes = []
    for j, h in enumerate(np.arange(2.38 if volcanic else 1.13, 18, 2.55)):
        for u in np.arange(1.8+2.15*(j%2), 92.1, 4.3):
            mask = abs(x-u) < .72
            if h < lower[mask].max()+.84 or h > upper[mask].min()-.84:
                continue
            if any(l < u < r and a < h < b for l,r,a,b in clear):
                continue
            cx, cy = X0+u, base-h
            if volcanic:
                strokes.append([(cx-.51,cy-.43), (cx,cy+.45), (cx+.51,cy-.43)])
            else:
                strokes.extend([[(cx-.51,cy),(cx+.51,cy)],[(cx,cy-.51),(cx,cy+.51)]])
    col = tint(RED if volcanic else BLUE, .74, COVER if volcanic else BASEMENT)
    ax.add_collection(LineCollection(strokes, colors=col, linewidths=.46,
                                     capstyle="round", joinstyle="round", zorder=4))


def unroofing(ax):
    heading(ax, X0-.5, 6.1, "(b)  Unroofing of one source")
    key(ax, 6.1, "Former surface", 164, 133)
    x, contact, beds, surfaces = section_geometry()
    xx = X0+x
    for i, (base, land, stage) in enumerate(zip(BASE, surfaces, ("Early", "Middle", "Late"))):
        roof = np.minimum(land, contact)
        # Stop at the first landward pinch-out. Higher strata cannot extend
        # through the mountain front into a separate valley in the source.
        wedges = []
        for bed in beds[:i+2]:
            edge = np.flatnonzero(land >= bed)[0]
            assert x[edge] < 34
            wedges.append(np.where(x < x[edge], bed, land))
        top = wedges[-1]
        def layer(lo, hi, col):
            # Include both ends of a pinch-out, omit coincident path segments.
            visible = np.convolve((hi > lo).astype(int), [1,1,1], mode="same") > 0
            ax.fill_between(xx, base-lo, base-hi, where=visible, facecolor=col,
                            lw=0, zorder=1)
        layer(np.zeros_like(x), roof, BASEMENT)
        layer(roof, land, COVER)
        # Basin strata remain fixed once deposited. Grey bedding is separate
        # from the two source lithologies and carries no compositional scale.
        prev = land
        for k, bed in enumerate(wedges):
            assert np.all(bed >= prev)
            layer(prev, bed, ("#DFE5E9", "#F1F4F5")[k%2])
            prev = bed
        for bed in wedges[:-1]:
            visible = bed > land
            line(ax, xx[visible], base-bed[visible], GREY, .47)
        line(ax, xx[land < top], base-land[land < top], GREY, .65)
        line(ax, xx, base-np.where(contact < land, contact, np.nan), INK, .65)
        line(ax, [X0, X0, X1, X1], [base-top[0], base, base, base-top[-1]], GREY, .6)
        line(ax, xx, base-top, lw=1.04)
        ornaments(ax, x, base, np.zeros_like(x), roof, False,
                  [(42,82,1.,5.)] if i==0 else [])
        ornaments(ax, x, base, roof, land, True, [(46,75,9.4,14.0)] if i==0 else [])
        label(ax, X0, base-15., stage, 8.6, bold=True, ha="left")
        arrow(ax, (X0+34.4,base-11.65), (X0+18.5,base-BED[i]-1.8),
              control=(X0+26.8,base-14.2), head=1.95, lw=.95)
        # A tie to the uppermost bed connects each row to its spectrum.
        line(ax, [65, X0+6], [RIDGES[i]]*2, GREY, .53)
        ax.plot(X0+6, RIDGES[i], "o", ms=2.85, mec="none", mfc=INK, zorder=10)
    base = BASE[0]
    label(ax, X0+60., base-11.68, "Volcanic cover", 8.3, bold=True)
    label(ax, X0+62., base-3.25, "Crystalline basement", 8.25, bold=True)
    label(ax, X0, base-10.05, "Basin sample", 8.2, ha="left")
    line(ax, [X0+7.7,X0+6.25], [base-8.05,base-4.55], lw=.65)
    label(ax, X0+26.5, base-15., "Transport", 8.2)
    label(ax, X0+68., BASE[1]-15., "Exposed basement", 8.2)
    line(ax, [X0+65.5,X0+63.1], [BASE[1]-12.85,BASE[1]-7.55], lw=.65)
    base = BASE[2]
    former = surfaces[0]
    use = x >= 36.75
    line(ax, xx[use], base-former[use], GREY, .9, DASH)
    for u in (51.5, 73.5):
        arrow(ax, (X0+u,base-13.4), (X0+u,base-8.25), color=GREY, lw=.85)
    label(ax, X0+62.5, base-11.25, "Erosion", 8.3)


def midpoints(ax):
    line(ax, [4,164], [77.7]*2, LIGHT, .8)
    heading(ax, 4, 83.15, "(c)  Midpoints for a translated peak")
    key(ax, 83.15, "Endpoint distributions", 164, 122.4)
    p, q, w = [peak(c, .051) for c in (.22, .78, .50)]
    assert np.allclose(p, q[::-1]) and np.argmax(w) == (np.argmax(p)+np.argmax(q))/2
    y, height = 113.7, 19.75
    for left, curve, col, title in [(6.5, (p+q)/2, BLUE, "Binwise L² midpoint"),
                                    (89.5, w, RED, "Wasserstein midpoint")]:
        span = 72.
        xp = left+span*X
        label(ax, left+span/2, 90.5, title, 9, bold=True, color=col)
        ax.fill_between(xp, y, y-height*curve, color=tint(col,.21), lw=0, zorder=1)
        # Stop *strokes* when they become indistinguishable from the axis.
        # The filled area and the sampled midpoint retain their complete tails.
        for v in (p,q):
            keep = v > .004
            line(ax, xp[keep], y-height*v[keep], GREY, .9, DASH)
        keep = curve > .004
        line(ax, xp, np.where(keep, y-height*curve, np.nan), col, 1.45)
        arrow(ax, (left, y), (left+span, y), lw=.82, head=1.85)
        label(ax, left+span/2, 119., "Zircon U–Pb age", 8.5)


def audit(fig, ax):
    """Independent of the local toolkit. Apply its extra checks if on PYTHONPATH."""
    fig.canvas.draw()
    boxes = []
    for t in ax.texts:
        b = t.get_window_extent().padded(fig.dpi/72.)
        assert t.get_fontsize() >= 8
        assert ax.bbox.contains(*b.p0) and ax.bbox.contains(*b.p1)
        for other, txt in boxes:
            assert not other.overlaps(b), (txt, t.get_text())
        boxes.append((b, t.get_text()))
    try:
        from layout_check import audit_figure
    except ImportError:
        pass
    else:
        issues = audit_figure(fig)
        assert not issues, issues
        print("geo-figures layout audit passed")
    print(len(boxes), "text boxes clear at 1 pt padding")


def build():
    fig = plt.figure(figsize=(W/25.4, H/25.4), dpi=150)
    ax = fig.add_axes([0,0,1,1], xlim=(0,W), ylim=(H,0))
    ax.set_axis_off()
    distributions(ax)
    unroofing(ax)
    midpoints(ax)
    audit(fig, ax)
    return fig


def comparison():
    """Stack the two complete previews at equal native scale, without resizing."""
    before = Image.open(ROOT / "fig01_v4_before.png").convert("RGB")
    after = Image.open(ROOT / "fig01_v5_after.png").convert("RGB")
    width = max(before.width, after.width)
    band = 95
    sheet = Image.new("RGB", (width, 2*band+before.height+after.height), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(findfont(FontProperties(family="DejaVu Sans",weight="bold")), 41)
    for pos, im, caption in [(0, before, "Before   /   V4"), (before.height+band, after, "After   /   V5")]:
        draw.rectangle((0,pos,width,pos+band-1), fill=INK)
        draw.text((48,pos+band//2), caption, font=font, anchor="lm", fill="white")
        sheet.paste(im, ((width-im.width)//2,pos+band))
    sheet.save(ROOT / "fig01_before_vs_after.png", dpi=(300,300))


def main():
    fig = build()
    fig.savefig(ROOT / "fig01_v5.pdf", metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(ROOT / "fig01_v5_after.png", dpi=300)
    crop = Bbox.from_extents(68/25.4, (H-76)/25.4, W/25.4, H/25.4)
    fig.savefig(ROOT / "fig01b_v5_zoom.png", dpi=600, bbox_inches=crop)
    plt.close(fig)
    comparison()


if __name__ == "__main__":
    main()
