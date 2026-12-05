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


REWARDS = {"sparse": sparse_reward, "shaped": shaped_reward}
