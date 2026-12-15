"""S5 (stretch): a small open-weight VLM fine-tuned on the dev split, served over an OpenAI-compatible API.

Same request shape as S2; the model name points at a models.yaml entry with provider openai_compat.
Training data comes from `gstract export-finetune` (page images + ground-truth JSON).
"""

from __future__ import annotations

from gstract.strategies.s2_vlm import VLMDirect


class FineTuned(VLMDirect):
    name = "S5"

    def __init__(self, model: str = "qwen-vl", **kw):
        super().__init__(model=model, **kw)
