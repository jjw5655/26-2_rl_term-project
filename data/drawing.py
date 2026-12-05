"""Third-angle orthographic drawing (TOP / FRONT / RIGHT) of a CadQuery shape.

Edges come from OpenCASCADE hidden-line removal (HLR), so silhouettes of curved
faces are drawn and hidden edges are dashed, as in a real engineering drawing.
Overall sizes are dimensioned with numbers; feature sizes go in a notes box.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepLib import BRepLib
from OCP.GCPnts import GCPnts_QuasiUniformDeflection
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.HLRAlgo import HLRAlgo_Projector
from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

# view name -> (direction towards the viewer, 2D x-axis). The 2D coordinates are then
# FRONT = (X, Z), TOP = (X, Y), RIGHT = (Y, Z) in world coordinates.
VIEWS = {
    "FRONT": ((0, -1, 0), (1, 0, 0)),
    "TOP": ((0, 0, 1), (1, 0, 0)),
    "RIGHT": ((1, 0, 0), (0, 1, 0)),
}


def _polylines(compound) -> list[np.ndarray]:
    if compound is None or compound.IsNull():
        return []
    BRepLib.BuildCurves3d_s(compound, 1e-6)
    lines = []
    exp = TopExp_Explorer(compound, TopAbs_EDGE)
    while exp.More():
        curve = BRepAdaptor_Curve(TopoDS.Edge_s(exp.Current()))
        pts = GCPnts_QuasiUniformDeflection(curve, 0.05)
        if pts.IsDone() and pts.NbPoints() >= 2:
            xy = [(pts.Value(i).X(), pts.Value(i).Y()) for i in range(1, pts.NbPoints() + 1)]
            lines.append(np.asarray(xy))
        exp.Next()
    return lines


def project(shape, view: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return (visible, hidden) 2D polylines of `shape` (a cq.Shape) for one view."""
    n, x = VIEWS[view]
    algo = HLRBRep_Algo()
    algo.Add(shape.wrapped)
    algo.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*n), gp_Dir(*x))))
    algo.Update()
    algo.Hide()
    h = HLRBRep_HLRToShape(algo)
    visible = _polylines(h.VCompound()) + _polylines(h.Rg1LineVCompound()) + _polylines(h.OutLineVCompound())
    hidden = _polylines(h.HCompound()) + _polylines(h.OutLineHCompound())
    return visible, hidden


def _dim(ax, p0, p1, offset, text, fs):
    """Linear dimension between p0 and p1, drawn `offset` away (perpendicular, sign gives side)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    a, b = p0 + nrm * offset, p1 + nrm * offset
    ext = nrm * (np.sign(offset) * 1.5)
    kw = dict(color="black", lw=0.6)
    ax.plot(*zip(p0 + nrm * np.sign(offset) * 1.0, a + ext), **kw)
    ax.plot(*zip(p1 + nrm * np.sign(offset) * 1.0, b + ext), **kw)
    ax.annotate("", xy=a, xytext=b, arrowprops=dict(arrowstyle="<|-|>", color="black", lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=8))
    mid = (a + b) / 2 + nrm * np.sign(offset) * 1.2
    rot = 90 if abs(d[0]) < 1e-9 else 0
    ha = "center" if rot == 0 else ("right" if offset < 0 else "left")
    va = ("top" if offset < 0 else "bottom") if rot == 0 else "center"
    ax.text(*mid, text, fontsize=fs, ha=ha, va=va, rotation=rot, rotation_mode="anchor" if rot else "default",
            bbox=dict(fc="white", ec="none", pad=0.5))


def render(shape, out_path: str, notes: list[str] | None = None, px: int = 768) -> list[str]:
    bb = shape.BoundingBox()
    W, D, H = bb.xlen, bb.ylen, bb.zlen
    gap = max(W, D, H) * 0.45 + 12
    off = gap * 0.35
    # placement of each view (third-angle): FRONT at origin, TOP above, RIGHT to the right
    origin = {"FRONT": (bb.xmin, bb.zmin, 0, 0), "TOP": (bb.xmin, bb.ymin, 0, H + gap), "RIGHT": (bb.ymin, bb.zmin, W + gap, 0)}

    fig = plt.figure(figsize=(px / 96, px / 96), dpi=96)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_aspect("equal")
    ax.axis("off")
    fs = 11

    for view, (u0, v0, du, dv) in origin.items():
        visible, hidden = project(shape, view)
        for pl in hidden:
            ax.plot(pl[:, 0] - u0 + du, pl[:, 1] - v0 + dv, color="black", lw=0.9, ls=(0, (4, 2.5)))
        for pl in visible:
            ax.plot(pl[:, 0] - u0 + du, pl[:, 1] - v0 + dv, color="black", lw=1.6, solid_capstyle="round")

    fmt = lambda v: f"{v:.0f}" if abs(v - round(v)) < 1e-6 else f"{v:.1f}"
    _dim(ax, (0, 0), (W, 0), off, fmt(W), fs)                 # width, below FRONT
    _dim(ax, (0, 0), (0, H), off, fmt(H), fs)                 # height, left of FRONT
    _dim(ax, (0, H + gap), (0, H + gap + D), off, fmt(D), fs)  # depth, left of TOP

    lab = dict(fontsize=fs, ha="center", va="top", fontweight="bold")
    ax.text(W / 2, -off - 6.5, "FRONT", **lab)
    ax.text(W / 2, H + gap - 3.5, "TOP", **lab)
    ax.text(W + gap + D / 2, -off - 6.5, "RIGHT", **lab)

    note_lines = ["UNITS: mm"] + (notes or [])
    note = ax.text(W + gap, H + gap + D, "NOTES\n" + "\n".join(note_lines), fontsize=fs, ha="left", va="top",
                   family="monospace", bbox=dict(fc="white", ec="black", lw=0.8, pad=4))

    # equal margins around everything
    xmax, ymax = W + gap + max(D, 70), H + gap + D
    xmin, ymin = -off - 14, -off - 14
    span = max(xmax - xmin, ymax - ymin) + 10
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    ax.set_xlim(cx - span / 2, cx + span / 2)
    ax.set_ylim(cy - span / 2, cy + span / 2)
    issues = _layout_issues(fig, ax, note, {"TOP": (0, H + gap, W, H + gap + D), "RIGHT": (W + gap, 0, W + gap + D, H)})
    fig.savefig(out_path, dpi=96, facecolor="white")
    plt.close(fig)
    return issues


def _layout_issues(fig, ax, note, regions: dict) -> list[str]:
    """Texts that leave the image, or a notes box that covers a view (both in pixels)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    issues = []
    for t in ax.texts:
        bb = t.get_window_extent(r)
        if bb.x0 < fb.x0 or bb.y0 < fb.y0 or bb.x1 > fb.x1 or bb.y1 > fb.y1:
            issues.append(f"text {t.get_text()!r} clipped")
    nb = note.get_bbox_patch().get_window_extent(r)
    for name, (x0, y0, x1, y1) in regions.items():
        (px0, py0), (px1, py1) = ax.transData.transform([(x0, y0), (x1, y1)])
        if nb.x0 < px1 and nb.x1 > px0 and nb.y0 < py1 and nb.y1 > py0:
            issues.append(f"notes overlap {name}")
    return issues
