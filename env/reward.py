"""Episode rewards computed from executor metrics (see env/cad_executor.py)."""


def sparse_reward(m: dict) -> float:
    """IoU if the code produced a solid, else 0."""
    return float(m["iou"]) if m["valid_solid"] else 0.0


def shaped_reward(m: dict) -> float:
    """Dense partial credit, max 1.0: syntax 0.10, solid 0.20, volume 0.15, bbox 0.15, IoU 0.40."""
    r = 0.10 * bool(m["syntax_ok"])
    if m["valid_solid"]:
        r += 0.20 + 0.15 * m["vol_sim"] + 0.15 * m["bbox_iou"] + 0.40 * m["iou"]
    return r


def sharp_reward(m: dict) -> float:
    """Partial credit for runnable code, but the geometry term is IoU cubed: syntax 0.10, solid 0.10,
    IoU^3 0.80. Only near-exact shapes score high: a bounding box drawn for a cylinder
    (IoU = pi/4) earns 0.59 here, against 0.88 under `shaped` and 1.0 for the cylinder.
    """
    r = 0.10 * bool(m["syntax_ok"])
    if m["valid_solid"]:
        r += 0.10 + 0.80 * m["iou"] ** 3
    return r


def topo_reward(m: dict) -> float:
    """0.7 x shaped + 0.3 x through-hole similarity (g_min + 1) / (g_max + 1), g = genus.

    3D IoU barely notices small holes: a flange drawn as a plain disk keeps IoU ~0.83.
    Matching the number of through holes (block with hole: 1, flange: 1 + bolts) is
    rewarded separately, with partial credit for getting some of them.
    """
    r = 0.7 * shaped_reward(m)
    if m["valid_solid"] and "genus_pred" in m:
        gp, gg = max(m["genus_pred"], 0), max(m["genus_gt"], 0)
        r += 0.3 * (min(gp, gg) + 1) / (max(gp, gg) + 1)
    return r


REWARDS = {"sparse": sparse_reward, "shaped": shaped_reward, "sharp": sharp_reward, "topo": topo_reward}
