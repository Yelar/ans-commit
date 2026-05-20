from __future__ import annotations

import logging
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


def _resolve_dtype(dtype_name: str | None):
    if dtype_name is None or dtype_name == "auto":
        return "auto"
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype {dtype_name!r}")
    return mapping[dtype_name]


def get_model_input_device(model) -> torch.device:
    for param in model.parameters():
        if param.device.type != "meta":
            return param.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_tokenizer_and_model(config: dict[str, Any]):
    model_cfg = config["model"]
    model_names = [model_cfg["name"]]
    fallback_name = model_cfg.get("fallback_name")
    if fallback_name:
        model_names.append(fallback_name)

    trust_remote_code = bool(model_cfg.get("trust_remote_code", True))
    dtype = _resolve_dtype(model_cfg.get("dtype", "auto"))
    device = model_cfg.get("device", "auto")
    last_error: Exception | None = None

    for idx, model_name in enumerate(model_names):
        used_fallback = idx > 0
        try:
            logger.info("Loading tokenizer: %s", model_name)
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=trust_remote_code,
            )
            if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
                tokenizer.pad_token = tokenizer.eos_token

            model_kwargs: dict[str, Any] = {
                "trust_remote_code": trust_remote_code,
                "torch_dtype": dtype,
            }
            if device == "auto":
                model_kwargs["device_map"] = "auto"

            logger.info("Loading model: %s", model_name)
            model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
            if device != "auto":
                model.to(device)
            model.eval()

            load_info = {
                "model_name": model_name,
                "used_fallback": used_fallback,
                "device": str(get_model_input_device(model)),
                "dtype": str(dtype),
            }
            if used_fallback:
                logger.warning("Primary model failed; using fallback model %s", model_name)
            logger.info("Model loaded: %s", load_info)
            return model, tokenizer, load_info
        except Exception as exc:
            last_error = exc
            logger.warning("Failed to load model %s: %s", model_name, exc)

    raise RuntimeError(f"Could not load primary or fallback model. Last error: {last_error}")
