"""Parametric shape templates.

Each template samples integer-mm parameters and turns them into
(1) a short ground-truth CadQuery program and
(2) drawing notes for feature sizes that the overall W/D/H dimensions do not show.
"""

import random

TEMPLATES = ["box", "cylinder", "block_with_hole", "l_bracket", "flange"]


def _even(rng: random.Random, lo: int, hi: int) -> int:
    return 2 * rng.randint((lo + 1) // 2, hi // 2)


def sample_params(name: str, rng: random.Random) -> dict:
    if name == "box":
        return {"w": rng.randint(10, 80), "d": rng.randint(10, 80), "h": rng.randint(10, 80)}
    if name == "cylinder":
        return {"dia": _even(rng, 10, 80), "h": rng.randint(10, 80)}
    if name == "block_with_hole":
        w, d = rng.randint(20, 80), rng.randint(20, 80)
        return {"w": w, "d": d, "h": rng.randint(10, 60), "hole": _even(rng, 4, int(0.6 * min(w, d)))}
    if name == "l_bracket":
        length, height = rng.randint(30, 80), rng.randint(30, 80)
        t = rng.randint(4, min(12, min(length, height) // 3))
        return {"length": length, "height": height, "t": t, "width": rng.randint(15, 60)}
    if name == "flange":
        while True:
            dia, t = _even(rng, 40, 100), rng.randint(5, 20)
            bore = _even(rng, int(0.2 * dia), int(0.4 * dia))
            bolt = _even(rng, 4, 10)
            if bore + bolt + 6 > dia - bolt - 6:
                continue
            pcd = _even(rng, bore + bolt + 6, dia - bolt - 6)
            # keep >= 3 mm of material around every bolt hole
            if bore / 2 + 3 <= pcd / 2 - bolt / 2 and pcd / 2 + bolt / 2 <= dia / 2 - 3:
                return {"dia": dia, "t": t, "bore": bore, "n_bolts": rng.choice([4, 6]), "bolt": bolt, "pcd": pcd}
    raise ValueError(name)


def gt_code(name: str, p: dict) -> str:
    head = "import cadquery as cq\n\n"
    if name == "box":
        body = f"result = cq.Workplane(\"XY\").box({p['w']}, {p['d']}, {p['h']})\n"
    elif name == "cylinder":
        body = f"result = cq.Workplane(\"XY\").circle({p['dia'] / 2:g}).extrude({p['h']})\n"
    elif name == "block_with_hole":
        body = (
            "result = (\n"
            f"    cq.Workplane(\"XY\").box({p['w']}, {p['d']}, {p['h']})\n"
            f"    .faces(\">Z\").workplane().hole({p['hole']})\n"
            ")\n"
        )
    elif name == "l_bracket":
        L, H, t = p["length"], p["height"], p["t"]
        body = (
            "result = (\n"
            "    cq.Workplane(\"XZ\")\n"
            f"    .polyline([(0, 0), ({L}, 0), ({L}, {t}), ({t}, {t}), ({t}, {H}), (0, {H})]).close()\n"
            f"    .extrude({p['width']})\n"
            ")\n"
        )
    elif name == "flange":
        body = (
            "result = (\n"
            f"    cq.Workplane(\"XY\").circle({p['dia'] / 2:g}).extrude({p['t']})\n"
            f"    .faces(\">Z\").workplane().hole({p['bore']})\n"
            f"    .faces(\">Z\").workplane().polarArray({p['pcd'] / 2:g}, 0, 360, {p['n_bolts']}).hole({p['bolt']})\n"
            ")\n"
        )
    else:
        raise ValueError(name)
    return head + body


def notes(name: str, p: dict) -> list[str]:
    """Feature sizes written in the drawing's notes box (overall sizes are dimensioned on the views)."""
    if name == "block_with_hole":
        return [f"THRU HOLE Ø{p['hole']}, CENTERED"]
    if name == "l_bracket":
        return [f"WALL THICKNESS {p['t']}"]
    if name == "flange":
        return [
            f"CENTER BORE Ø{p['bore']} THRU",
            f"{p['n_bolts']}x Ø{p['bolt']} THRU, EQUALLY SPACED",
            f"ON Ø{p['pcd']} BOLT CIRCLE",
        ]
    return []
