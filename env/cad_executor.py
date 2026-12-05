"""Sandboxed execution of generated CadQuery code.

Every program runs in a fresh subprocess with a timeout and memory limit, so an
infinite loop or an OpenCASCADE segfault costs one sample, not the training run.
"""

import json
import resource
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORKER = Path(__file__).with_name("_cad_worker.py")
MARK = "@@RESULT@@"
MEM_LIMIT = 8 * 1024**3


def empty_metrics() -> dict:
    return {
        "syntax_ok": False, "exec_ok": False, "valid_solid": False,
        "iou": 0.0, "bbox_iou": 0.0, "vol_sim": 0.0, "error": "",
    }


def _limit_memory() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (MEM_LIMIT, MEM_LIMIT))


def execute(code: str, gt_step: str, timeout: float = 15.0, export_dir: str | None = None) -> dict:
    """Run `code`, then score its `result` against the STEP file `gt_step`."""
    m = empty_metrics()
    try:
        compile(code, "<generated>", "exec")
        m["syntax_ok"] = bool(code.strip())
    except (SyntaxError, ValueError) as e:
        m["error"] = f"SyntaxError: {e}"[:300]
        return m
    if not m["syntax_ok"]:
        m["error"] = "empty code"
        return m
    payload = json.dumps({"code": code, "gt_step": str(Path(gt_step).resolve()), "export_dir": export_dir})
    with tempfile.TemporaryDirectory() as cwd:
        try:
            p = subprocess.run(
                [sys.executable, str(WORKER)], input=payload, capture_output=True, text=True,
                timeout=timeout, cwd=cwd, preexec_fn=_limit_memory,
            )
        except subprocess.TimeoutExpired:
            m["error"] = "Timeout"
            return m
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith(MARK)]
    if not lines:
        m["error"] = f"crash (exit {p.returncode}): {p.stderr.strip()[-200:]}"
        return m
    m.update(json.loads(lines[-1][len(MARK):]))
    return m


def execute_batch(codes: list[str], gt_steps: list[str], workers: int = 16, **kw) -> list[dict]:
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda a: execute(*a, **kw), zip(codes, gt_steps)))
