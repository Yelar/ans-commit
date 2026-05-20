#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import StoppingCriteriaList

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.causal_interventions import (  # noqa: E402
    CausalSite,
    _hidden_vector_from_payload,
    _module_for_hidden_state_index,
    _patch_replacement,
    _replace_vectors,
    load_activation_payloads,
    train_probe_direction_bundle,
)
from src.analysis.parse_answers import parse_final_answer
from src.models.generate import FinalAnswerStoppingCriteria
from src.models.load_model import get_model_input_device, load_tokenizer_and_model
from src.utils.io import ensure_dir, load_yaml, read_jsonl, resolve_path, write_json
from src.utils.seed import set_seed

LABELS = ["A", "B", "C", "D"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Small regenerated-answer check for prompt-last activation patching.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-examples", type=int, default=40)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--output-dir", default="outputs/runs/milestone3/regeneration_prompt_last")
    return parser.parse_args()


def _choose_pairs(payloads, bundle, site: CausalSite, target: str, max_examples: int, seed: int):
    rng = np.random.default_rng(seed + 909)
    payload_by_id = {payload["example_id"]: payload for payload in payloads}
    source_by_label = {label: [] for label in LABELS}
    for source_id in bundle["train_ids"]:
        payload = payload_by_id[source_id]
        label = payload.get(target)
        if label in LABELS and _hidden_vector_from_payload(payload, site) is not None:
            source_by_label[label].append(payload)

    pairs = []
    for target_id in bundle["eval_ids"]:
        target_payload = payload_by_id[target_id]
        target_label = target_payload.get(target)
        if target_label not in LABELS or _hidden_vector_from_payload(target_payload, site) is None:
            continue
        source_labels = [label for label in LABELS if label != target_label and source_by_label[label]]
        if not source_labels:
            continue
        source_label = source_labels[int(rng.integers(0, len(source_labels)))]
        pool = source_by_label[source_label]
        source_payload = pool[int(rng.integers(0, len(pool)))]
        pairs.append((target_payload, source_payload, target_label, source_label))
        if len(pairs) >= max_examples:
            break
    return pairs


def _generate_with_replacement(model, tokenizer, prompt: str, site: CausalSite, replacement: torch.Tensor, max_new_tokens: int):
    device = get_model_input_device(model)
    encoded = tokenizer(prompt, return_tensors="pt")
    encoded = {key: value.to(device) for key, value in encoded.items()}
    prompt_len = int(encoded["input_ids"].shape[1])
    module = _module_for_hidden_state_index(model, site.layer)
    site_positions = torch.tensor([prompt_len - 1], dtype=torch.long)

    def hook_fn(_module, _inputs, output):
        if isinstance(output, tuple):
            hidden = output[0].clone()
            rest = output[1:]
            if site_positions[0].item() < hidden.shape[1]:
                hidden = _replace_vectors(hidden, site_positions, replacement[None, :])
            return (hidden,) + rest
        hidden = output.clone()
        if site_positions[0].item() < hidden.shape[1]:
            hidden = _replace_vectors(hidden, site_positions, replacement[None, :])
        return hidden

    handle = module.register_forward_hook(hook_fn)
    try:
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                return_dict_in_generate=True,
                stopping_criteria=StoppingCriteriaList(
                    [FinalAnswerStoppingCriteria(tokenizer=tokenizer, prompt_len=prompt_len)]
                ),
            )
    finally:
        handle.remove()

    sequence = generated.sequences[0].detach().cpu()
    generated_token_ids = sequence[prompt_len:].tolist()
    text = tokenizer.decode(generated_token_ids, skip_special_tokens=True)
    parsed, ok = parse_final_answer(text)
    return text, parsed, ok


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    config = load_yaml(resolve_path(args.config))
    seed = int(config["probe"].get("seed", 0))
    set_seed(seed)
    site = CausalSite(name="l30_prompt_last", layer=30, position="prompt_last")
    target = config.get("patching", {}).get("target", config.get("causal", {}).get("target", "model_final_answer"))
    output_dir = ensure_dir(resolve_path(args.output_dir))

    generation_path = resolve_path(Path(config["generation"]["output_dir"]) / "generations.jsonl")
    generations = {row["id"]: row for row in read_jsonl(generation_path)}
    payloads = load_activation_payloads(resolve_path(Path(config["generation"]["output_dir"]) / "activations"))
    bundle = train_probe_direction_bundle(
        payloads=payloads,
        site=site,
        target=target,
        test_size=float(config.get("patching", {}).get("test_size", config["probe"].get("test_size", 0.25))),
        seed=seed,
        max_eval_examples=max(args.max_examples * 2, args.max_examples),
    )
    pairs = _choose_pairs(payloads, bundle, site, target, args.max_examples, seed)
    print(f"Selected regeneration pairs: {len(pairs)}")

    model, tokenizer, load_info = load_tokenizer_and_model(config)
    records = []
    directions = bundle["probe_dirs"]
    for idx, (target_payload, source_payload, target_label, source_label) in enumerate(pairs, start=1):
        row = generations[target_payload["example_id"]]
        target_hidden = _hidden_vector_from_payload(target_payload, site)
        source_hidden = _hidden_vector_from_payload(source_payload, site)
        assert target_hidden is not None and source_hidden is not None
        for patch_mode in ["full_vector", "probe_subspace"]:
            replacement = _patch_replacement(
                patch_mode=patch_mode,
                target_hidden=target_hidden,
                source_hidden=source_hidden,
                target_label=target_label,
                source_label=source_label,
                directions=directions,
            )
            text, parsed, ok = _generate_with_replacement(
                model=model,
                tokenizer=tokenizer,
                prompt=row["prompt"],
                site=site,
                replacement=replacement,
                max_new_tokens=args.max_new_tokens,
            )
            records.append(
                {
                    "target_example_id": target_payload["example_id"],
                    "source_example_id": source_payload["example_id"],
                    "target_label": target_label,
                    "source_label": source_label,
                    "patch_mode": patch_mode,
                    "parsed_answer": parsed,
                    "parse_success": ok,
                    "flipped_to_source": ok and parsed == source_label,
                    "stayed_target": ok and parsed == target_label,
                    "generated_text": text,
                }
            )
        if idx % 10 == 0:
            print(f"Completed {idx}/{len(pairs)} target pairs")

    summary = {}
    for patch_mode in ["full_vector", "probe_subspace"]:
        subset = [r for r in records if r["patch_mode"] == patch_mode]
        parsed = [r for r in subset if r["parse_success"]]
        summary[patch_mode] = {
            "n": len(subset),
            "parse_success": len(parsed) / len(subset) if subset else 0.0,
            "flipped_to_source": sum(r["flipped_to_source"] for r in parsed) / len(parsed) if parsed else 0.0,
            "stayed_target": sum(r["stayed_target"] for r in parsed) / len(parsed) if parsed else 0.0,
        }

    records_path = output_dir / "regeneration_prompt_last_records.jsonl"
    with records_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    write_json(output_dir / "regeneration_prompt_last_summary.json", {"model_load_info": load_info, "summary": summary})
    print(f"Wrote records: {records_path}")
    print(f"Summary: {summary}")


if __name__ == "__main__":
    main()
