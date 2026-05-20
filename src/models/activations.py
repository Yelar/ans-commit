from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

from src.analysis.parse_answers import find_answer_spans
from src.models.load_model import get_model_input_device
from src.utils.io import ensure_dir, safe_filename


def choose_selected_layers(selected_layers_cfg: Any, num_hidden_states: int) -> list[int]:
    if selected_layers_cfg == "auto":
        candidates = [0, num_hidden_states // 3, (2 * num_hidden_states) // 3, num_hidden_states - 1]
    else:
        candidates = [int(layer) for layer in selected_layers_cfg]
    selected = sorted({layer for layer in candidates if 0 <= layer < num_hidden_states})
    if not selected:
        raise ValueError(f"No valid selected layers from {selected_layers_cfg!r}")
    return selected


def _char_to_generated_token_idx(
    tokenizer,
    generated_text: str,
    char_idx: int,
    generated_len: int,
) -> int | None:
    if generated_len <= 0:
        return None

    try:
        encoded = tokenizer(
            generated_text,
            return_offsets_mapping=True,
            add_special_tokens=False,
        )
        offsets = encoded["offset_mapping"]
    except Exception:
        offsets = []

    token_idx: int | None = None
    for idx, (start, end) in enumerate(offsets):
        if start <= char_idx < end:
            token_idx = idx
            break
        if start >= char_idx:
            token_idx = idx
            break

    if token_idx is None:
        return None
    return max(0, min(int(token_idx), generated_len - 1))


def _fractional_reasoning_token_idx(final_answer_start_idx: int | None, fraction: float) -> int | None:
    if final_answer_start_idx is None or final_answer_start_idx <= 0:
        return None
    last_reasoning_idx = final_answer_start_idx - 1
    return int(round(last_reasoning_idx * fraction))


def compute_positions(
    tokenizer,
    generated_text: str,
    prompt_token_ids: list[int],
    generated_token_ids: list[int],
) -> dict[str, int | None]:
    prompt_len = len(prompt_token_ids)
    generated_len = len(generated_token_ids)
    _, letter_span, full_answer_span, _ = find_answer_spans(generated_text)
    answer_token_idx = (
        _char_to_generated_token_idx(tokenizer, generated_text, letter_span[0], generated_len)
        if letter_span is not None
        else None
    )
    final_answer_start_idx = (
        _char_to_generated_token_idx(tokenizer, generated_text, full_answer_span[0], generated_len)
        if full_answer_span is not None
        else None
    )
    reasoning_25_idx = _fractional_reasoning_token_idx(final_answer_start_idx, 0.25)
    reasoning_50_idx = _fractional_reasoning_token_idx(final_answer_start_idx, 0.50)
    reasoning_75_idx = _fractional_reasoning_token_idx(final_answer_start_idx, 0.75)

    positions: dict[str, int | None] = {
        "prompt_last": prompt_len - 1 if prompt_len > 0 else None,
        "gen_first": prompt_len if generated_len > 0 else None,
        "reasoning_25pct": prompt_len + reasoning_25_idx if reasoning_25_idx is not None else None,
        "reasoning_50pct": prompt_len + reasoning_50_idx if reasoning_50_idx is not None else None,
        "reasoning_75pct": prompt_len + reasoning_75_idx if reasoning_75_idx is not None else None,
        "pre_final_answer": prompt_len + answer_token_idx - 1 if answer_token_idx is not None and answer_token_idx > 0 else None,
        "answer_letter": prompt_len + answer_token_idx if answer_token_idx is not None else None,
        "gen_last": prompt_len + generated_len - 1 if generated_len > 0 else None,
    }
    return positions


def extract_and_save_hidden_states(
    model,
    tokenizer,
    generation_record: dict[str, Any],
    output_dir: str | Path,
    selected_layers_cfg: Any = "auto",
    requested_positions: list[str] | None = None,
) -> dict[str, Any]:
    """Run a second forward pass and save selected hidden-state vectors.

    Saved tensors have shape [num_selected_layers, d_model] for each position.
    """
    prompt_token_ids = list(generation_record["prompt_token_ids"])
    generated_token_ids = list(generation_record["generated_token_ids"])
    input_ids_list = prompt_token_ids + generated_token_ids
    if not input_ids_list:
        raise ValueError("Cannot extract activations from empty token sequence")

    device = get_model_input_device(model)
    input_ids = torch.tensor([input_ids_list], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )

    hidden_states = outputs.hidden_states
    num_hidden_states = len(hidden_states)
    selected_layers = choose_selected_layers(selected_layers_cfg, num_hidden_states)
    positions = compute_positions(
        tokenizer=tokenizer,
        generated_text=generation_record.get("generated_text", ""),
        prompt_token_ids=prompt_token_ids,
        generated_token_ids=generated_token_ids,
    )

    if requested_positions is not None:
        positions = {name: positions.get(name) for name in requested_positions}

    seq_len = hidden_states[0].shape[1]
    saved_hidden_states: dict[str, torch.Tensor] = {}
    for position_name, position_idx in positions.items():
        if position_idx is None or position_idx < 0 or position_idx >= seq_len:
            continue
        layer_vectors = [
            hidden_states[layer][0, position_idx, :].detach().float().cpu()
            for layer in selected_layers
        ]
        saved_hidden_states[position_name] = torch.stack(layer_vectors, dim=0)

    payload = {
        "example_id": generation_record["id"],
        "subject": generation_record["subject"],
        "selected_layers": selected_layers,
        "positions": positions,
        "hidden_states": saved_hidden_states,
        "num_returned_hidden_states": num_hidden_states,
        "hidden_state_index_note": "Index 0 is usually token embeddings; later indices are block outputs.",
        "model_final_answer": generation_record.get("model_final_answer"),
        "correct_label": generation_record.get("correct_label"),
    }

    output_dir = ensure_dir(output_dir)
    output_path = output_dir / f"{safe_filename(generation_record['id'])}.pt"
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            torch.save(payload, output_path)
            last_error = None
            break
        except RuntimeError as exc:
            last_error = exc
            ensure_dir(output_dir)
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
    if last_error is not None:
        raise last_error

    del outputs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "activation_path": str(output_path),
        "selected_layers": selected_layers,
        "positions": positions,
        "shapes": {name: list(tensor.shape) for name, tensor in saved_hidden_states.items()},
        "num_returned_hidden_states": num_hidden_states,
    }
