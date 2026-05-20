from __future__ import annotations

from typing import Any
import re

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from src.models.load_model import get_model_input_device


class FinalAnswerStoppingCriteria(StoppingCriteria):
    def __init__(self, tokenizer, prompt_len: int):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.pattern = re.compile(r"\bfinal\s+answer\s*[:\-]?\s*(?:is\s*)?\(?\s*[ABCD]\s*\)?", re.IGNORECASE)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor | None = None, **kwargs) -> bool:
        generated_ids = input_ids[0, self.prompt_len :]
        if generated_ids.numel() == 0:
            return False
        # Keep this simple for debugging; one example is generated at a time.
        text = self.tokenizer.decode(generated_ids[-160:], skip_special_tokens=True)
        return bool(self.pattern.search(text))


def generate_one(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 128,
    do_sample: bool = False,
    temperature: float = 0.0,
) -> dict[str, Any]:
    device = get_model_input_device(model)
    encoded = tokenizer(prompt, return_tensors="pt")
    encoded = {key: value.to(device) for key, value in encoded.items()}
    prompt_len = int(encoded["input_ids"].shape[1])

    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": bool(do_sample),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "return_dict_in_generate": True,
        "stopping_criteria": StoppingCriteriaList(
            [FinalAnswerStoppingCriteria(tokenizer=tokenizer, prompt_len=prompt_len)]
        ),
    }
    if do_sample and temperature and temperature > 0:
        generation_kwargs["temperature"] = float(temperature)

    with torch.no_grad():
        generated = model.generate(**encoded, **generation_kwargs)

    sequence = generated.sequences[0].detach().cpu()
    prompt_token_ids = sequence[:prompt_len].tolist()
    generated_token_ids = sequence[prompt_len:].tolist()
    generated_text = tokenizer.decode(generated_token_ids, skip_special_tokens=True)

    return {
        "generated_text": generated_text,
        "prompt_token_ids": prompt_token_ids,
        "generated_token_ids": generated_token_ids,
        "full_token_ids": sequence.tolist(),
    }
