"""Runs one generated CadQuery program in its own process and compares it with the ground truth.

Reads {"code", "gt_step", "export_dir"} as JSON on stdin and prints one line "@@RESULT@@{json}".
Started by env/cad_executor.py; a crash or hang here only loses this one sample.
"""

import contextlib
import io
import json
import sys

MARK = "@@RESULT@@"


def to_shape(obj, cq):
    if isinstance(obj, cq.Workplane):
        return obj.findSolid()
    if isinstance(obj, cq.Shape):
        return obj
    raise TypeError(f"`result` is {type(obj).__name__}, not a cq.Workplane or cq.Shape")


def find_result(ns: dict, cq):
    if "result" in ns:
        return ns["result"]
    # lenient fallback: the last top-level variable holding geometry
    for v in reversed(list(ns.values())):
        if isinstance(v, (cq.Workplane, cq.Shape)):
            return v
    raise NameError("no `result` variable")


def single_solid(shape, cq):
    solids = shape.Solids()
    if not solids:
        raise ValueError("result has no solid")
    return solids[0] if len(solids) == 1 else solids[0].fuse(*solids[1:])


def centered(shape):
    return shape.translate(-shape.BoundingBox().center)


def genus(shape) -> int:
    """Number of through holes of a closed solid, from its Euler characteristic chi = 2 - 2g.

    chi = V - E + sum over faces of (2 - number of wires): a face with k inner wires (holes
    in it) is an annulus-like cell, not a disk. Seam edges keep periodic faces disk-like.
    """
    chi = len(shape.Vertices()) - len(shape.Edges()) + sum(2 - len(f.Wires()) for f in shape.Faces())
    return (2 - chi) // 2


def compare(pred, gt) -> dict:
    vp, vg = abs(pred.Volume()), abs(gt.Volume())
    out = {"pred_volume": vp, "gt_volume": vg}
    out["vol_sim"] = min(vp, vg) / max(vp, vg) if max(vp, vg) > 0 else 0.0
    bp, bg = pred.BoundingBox(), gt.BoundingBox()
    a, b = (bp.xlen, bp.ylen, bp.zlen), (bg.xlen, bg.ylen, bg.zlen)
    out["pred_bbox"] = list(a)
    inter_box = 1.0
    for x, y in zip(a, b):
        inter_box *= min(x, y)
    union_box = a[0] * a[1] * a[2] + b[0] * b[1] * b[2] - inter_box
    out["bbox_iou"] = inter_box / union_box if union_box > 0 else 0.0
    inter = abs(pred.intersect(gt).Volume())
    union = vp + vg - inter
    out["iou"] = min(max(inter / union, 0.0), 1.0) if union > 0 else 0.0
    out["genus_pred"], out["genus_gt"] = genus(pred), genus(gt)
    return out


def main() -> None:
    req = json.loads(sys.stdin.read())
    out = {}
    try:
        import cadquery as cq

        ns = {"cq": cq, "__name__": "__main__"}
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(compile(req["code"], "<generated>", "exec"), ns)
            out["exec_ok"] = True
            pred = single_solid(to_shape(find_result(ns, cq), cq), cq)
            if abs(pred.Volume()) < 1e-6:
                raise ValueError("result has zero volume")
            out["valid_solid"] = True
            out["is_valid_brep"] = bool(pred.isValid())
            gt = single_solid(cq.importers.importStep(req["gt_step"]).findSolid(), cq)
            pred, gt = centered(pred), centered(gt)
            out.update(compare(pred, gt))
            if req.get("export_dir"):
                cq.exporters.export(cq.Workplane().add(pred), f"{req['export_dir']}/pred.stl", tolerance=0.1)
                cq.exporters.export(cq.Workplane().add(gt), f"{req['export_dir']}/gt.stl", tolerance=0.1)
    except BaseException as e:  # noqa: BLE001 - generated code may raise anything, including SystemExit
        out["error"] = f"{type(e).__name__}: {e}"[:300]
    print(MARK + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
