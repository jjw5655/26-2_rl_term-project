"""Prompt shared by evaluation and GRPO training, plus code extraction from model replies."""

import re

SYSTEM_PROMPT = """You are an expert mechanical CAD engineer.
You are given an engineering drawing of one solid part in third-angle projection:
- TOP view (upper left): X to the right, Y up.
- FRONT view (lower left): X to the right, Z up.
- RIGHT view (lower right): Y to the right, Z up.
Solid lines are visible edges and dashed lines are hidden edges. The numbers are overall sizes in mm, and the NOTES box gives feature sizes.

Write CadQuery Python code that builds the part.
- Start with `import cadquery as cq`.
- Store the final part in a variable named `result`.
- Reply with a single ```python code block and nothing else.

Example of the expected style, for a different part (a 60 x 40 x 10 plate with a 16 mm diameter, 20 mm tall boss on top, and an 8 mm through hole in the boss):
```python
import cadquery as cq

plate = cq.Workplane("XY").box(60, 40, 10)
boss = cq.Workplane("XY").workplane(offset=5).circle(8).extrude(20)
result = plate.union(boss).faces(">Z").workplane().hole(8)
```"""

USER_PROMPT = "Write the CadQuery code for the part in this drawing."

IMAGE_MIN_PIXELS = 256 * 28 * 28
IMAGE_MAX_PIXELS = 512 * 28 * 28  # ~480 vision tokens for a 768x768 drawing; dimension numbers stay readable


MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"


def load_processor(model_id: str = MODEL_ID):
    """Processor with the image budget above and left padding for batched generation."""
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(model_id)
    proc.image_processor.size = {"shortest_edge": IMAGE_MIN_PIXELS, "longest_edge": IMAGE_MAX_PIXELS}
    proc.tokenizer.padding_side = "left"
    return proc


def trl_prompt() -> list[dict]:
    """Conversational prompt for TRL; the trainer inserts the dataset's `image` before the user text."""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": USER_PROMPT}]


def hf_messages(image) -> list[dict]:
    """Chat messages for a plain transformers processor call."""
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": USER_PROMPT}]},
    ]


_FENCE = re.compile(r"```[ \t]*(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", re.DOTALL | re.IGNORECASE)


def extract_code(reply: str) -> str:
    """Body of the first ``` block (a missing closing fence is allowed); else the whole reply."""
    m = _FENCE.search(reply)
    return (m.group(1) if m else reply).strip()
