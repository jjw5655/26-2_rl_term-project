"""Checks for the executor, rewards and prompt. Run: python -m tests.test_env"""

import json
import re
import time
from pathlib import Path

from env.cad_executor import execute, execute_batch
from env.prompt import SYSTEM_PROMPT, extract_code
from env.reward import sharp_reward, shaped_reward, sparse_reward, topo_reward

DATA = Path(__file__).resolve().parents[1] / "data" / "test"


def one_per_template() -> list[dict]:
    rows, seen = [], set()
    for line in open(DATA / "index.jsonl"):
        r = json.loads(line)
        if r["template"] not in seen:
            seen.add(r["template"])
            rows.append(r)
    return rows


def close(a, b, tol=1e-4):
    return abs(a - b) < tol


def test_gt_code_scores_one():
    rows = one_per_template()
    ms = execute_batch([r["gt_code"] for r in rows], [str(DATA / r["gt_step"]) for r in rows])
    for r, m in zip(rows, ms):
        assert m["valid_solid"] and close(m["iou"], 1.0), (r["id"], m)
        assert close(sparse_reward(m), 1.0) and close(shaped_reward(m), 1.0), (r["id"], m)
        assert close(sharp_reward(m), 1.0) and close(topo_reward(m), 1.0), (r["id"], m)


def test_translation_invariant():
    r = one_per_template()[2]  # block with hole
    m = execute(r["gt_code"] + "result = result.translate((13, -7, 40))\n", str(DATA / r["gt_step"]))
    assert close(m["iou"], 1.0), m


def test_wrong_size_partial_credit():
    r = one_per_template()[0]  # box
    w, d, h = r["params"]["w"], r["params"]["d"], r["params"]["h"]
    m = execute(f"import cadquery as cq\nresult = cq.Workplane('XY').box({w}, {d}, {h * 2})\n", str(DATA / r["gt_step"]))
    assert close(m["iou"], 0.5) and close(m["vol_sim"], 0.5), m
    assert 0.5 < shaped_reward(m) < 1.0 and close(sparse_reward(m), 0.5)


def test_bounding_box_hack():
    """A box with the cylinder's bounding box: IoU pi/4. `sharp` must leave a large gap to the real part."""
    r = one_per_template()[1]  # cylinder
    dia, h = r["params"]["dia"], r["params"]["h"]
    m = execute(f"import cadquery as cq\nresult = cq.Workplane('XY').box({dia}, {dia}, {h})\n", str(DATA / r["gt_step"]))
    assert abs(m["iou"] - 3.14159 / 4) < 0.01, m
    assert shaped_reward(m) > 0.85 and sharp_reward(m) < 0.6, (shaped_reward(m), sharp_reward(m))


def test_missing_holes():
    """A flange without its holes keeps a high IoU; the topology term must still mark it down."""
    r = one_per_template()[4]  # flange
    p = r["params"]
    m = execute(f"import cadquery as cq\nresult = cq.Workplane('XY').circle({p['dia'] / 2}).extrude({p['t']})\n",
                str(DATA / r["gt_step"]))
    assert m["genus_pred"] == 0 and m["genus_gt"] == 1 + p["n_bolts"], m
    assert m["iou"] > 0.7 and topo_reward(m) < shaped_reward(m) - 0.2, (m["iou"], topo_reward(m), shaped_reward(m))


def test_rotation_is_penalized():
    r = one_per_template()[3]  # L-bracket
    m = execute(r["gt_code"] + "result = result.rotate((0, 0, 0), (0, 0, 1), 90)\n", str(DATA / r["gt_step"]))
    assert m["valid_solid"] and m["iou"] < 0.9, m


def test_failures():
    gt = str(DATA / one_per_template()[0]["gt_step"])
    cases = {
        "syntax": ("result = cq.Workplane(", dict(syntax_ok=False), 0.0),
        "runtime": ("import cadquery as cq\nresult = cq.Workplane('XY').boxx(1, 2, 3)\n", dict(syntax_ok=True, exec_ok=False), 0.1),
        "no_solid": ("import cadquery as cq\nresult = cq.Workplane('XY').rect(10, 10)\n", dict(exec_ok=True, valid_solid=False), 0.1),
        "empty": ("", dict(syntax_ok=False), 0.0),
        "exit": ("import sys\nsys.exit(3)\n", dict(valid_solid=False), 0.1),
        "segfault": ("import ctypes\nctypes.string_at(0)\n", dict(valid_solid=False), 0.1),
    }
    for name, (code, expect, shaped) in cases.items():
        m = execute(code, gt)
        for k, v in expect.items():
            assert m[k] == v, (name, m)
        assert close(shaped_reward(m), shaped) and sparse_reward(m) == 0.0, (name, m)
        assert close(sharp_reward(m), shaped) and close(topo_reward(m), 0.7 * shaped), (name, m)


def test_timeout():
    gt = str(DATA / one_per_template()[0]["gt_step"])
    t = time.time()
    m = execute("while True:\n    pass\n", gt, timeout=5)
    assert m["error"] == "Timeout" and time.time() - t < 8, m


def test_result_fallback():
    r = one_per_template()[0]
    code = r["gt_code"].replace("result =", "part =")
    m = execute(code, str(DATA / r["gt_step"]))
    assert close(m["iou"], 1.0), m


def test_extract_code():
    assert extract_code("Sure!\n```python\nx = 1\n```\nDone") == "x = 1"
    assert extract_code("```\nx = 2\n```") == "x = 2"
    assert extract_code("```python\nx = 3\n") == "x = 3"  # truncated reply
    assert extract_code("x = 4") == "x = 4"


def test_prompt_example_runs():
    example = re.search(r"```python\n(.*?)```", SYSTEM_PROMPT, re.DOTALL).group(1)
    m = execute(example, str(DATA / one_per_template()[0]["gt_step"]))
    assert m["valid_solid"], m


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time()
            fn()
            print(f"ok  {name}  ({time.time() - t:.1f}s)")
