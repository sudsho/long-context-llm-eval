"""HF local runner. Loads a transformers model and runs greedy generation.

Useful for sanity comparisons against open-weight long-context models.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from src.runners.base import GenResult


@dataclass
class HFLocalRunner:
    name: str  # hf model id e.g. "Qwen/Qwen2.5-7B-Instruct"
    max_context: int
    device: str = "auto"

    def __post_init__(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(self.name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.name, torch_dtype="auto", device_map=self.device
        )
        self.model.eval()

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.0) -> GenResult:
        import torch

        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)
        in_tokens = int(inputs.input_ids.shape[-1])
        t0 = time.time()
        with torch.inference_mode():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
                pad_token_id=self.tok.eos_token_id,
            )
        dt = time.time() - t0
        gen = out_ids[0, in_tokens:]
        text = self.tok.decode(gen, skip_special_tokens=True)
        return GenResult(
            text=text,
            prompt_tokens=in_tokens,
            completion_tokens=int(gen.shape[-1]),
            latency_s=dt,
            model=self.name,
        )
