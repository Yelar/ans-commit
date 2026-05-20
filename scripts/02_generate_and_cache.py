#!/usr/bin/env python
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tqdm import tqdm

from src.analysis.metrics import summarize_generations
from src.analysis.parse_answers import parse_final_answer, run_parse_answer_smoke_tests
from src.data.format_prompts import format_mmlu_prompt
from src.utils.io import ensure_dir, load_yaml, read_jsonl, resolve_path, write_json, write_jsonl_line
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate CoT outputs and cache selected activations.")
    parser.add_argument("--config", required=True, help="Path to milestone YAML config.")
    parser.add_argument(
        "--skip-activations",
        action="store_true",
        help="Generate only; useful for quick parser/model checks.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to an existing generations.jsonl and skip ids already completed.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    run_parse_answer_smoke_tests()

    config = load_yaml(resolve_path(args.config))
    set_seed(int(config["data"].get("seed", 0)))

    data_path = resolve_path(config["data"]["output_path"])
    examples = read_jsonl(data_path)
    max_examples = int(config["generation"]["max_examples"])
    examples = examples[:max_examples]

    output_dir = ensure_dir(resolve_path(config["generation"]["output_dir"]))
    generations_path = output_dir / "generations.jsonl"
    activation_dir = output_dir / "activations"
    if not args.skip_activations:
        ensure_dir(activation_dir)

    from src.models.activations import extract_and_save_hidden_states
    from src.models.generate import generate_one
    from src.models.load_model import load_tokenizer_and_model

    model, tokenizer, load_info = load_tokenizer_and_model(config)
    print(f"Model loaded: {load_info['model_name']}")
    print(f"Fallback used: {load_info['used_fallback']}")
    print(f"Input device: {load_info['device']}")

    records = []
    writer_mode = "w"
    if args.resume and generations_path.exists():
        records = read_jsonl(generations_path)
        completed_ids = {str(row["id"]) for row in records if row.get("id") is not None}
        examples = [example for example in examples if str(example["id"]) not in completed_ids]
        writer_mode = "a"
        print(f"Resume enabled: loaded {len(records)} existing generation rows.")
        print(f"Remaining examples: {len(examples)}")

    first_activation_shapes_printed = False
    with generations_path.open(writer_mode, encoding="utf-8") as f:
        for example in tqdm(examples, desc="Generating"):
            prompt = example.get("prompt") or format_mmlu_prompt(example)
            generated = generate_one(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                max_new_tokens=int(config["generation"]["max_new_tokens"]),
                do_sample=bool(config["generation"].get("do_sample", False)),
                temperature=float(config["generation"].get("temperature", 0.0)),
            )
            parsed_answer, parse_success = parse_final_answer(generated["generated_text"])
            is_correct = parse_success and parsed_answer == example["correct_label"]

            record = {
                "id": example["id"],
                "subject": example["subject"],
                "prompt": prompt,
                "generated_text": generated["generated_text"],
                "prompt_token_ids": generated["prompt_token_ids"],
                "generated_token_ids": generated["generated_token_ids"],
                "model_final_answer": parsed_answer,
                "correct_label": example["correct_label"],
                "is_correct": bool(is_correct),
                "parse_success": bool(parse_success),
            }

            if not args.skip_activations:
                activation_info = extract_and_save_hidden_states(
                    model=model,
                    tokenizer=tokenizer,
                    generation_record=record,
                    output_dir=activation_dir,
                    selected_layers_cfg=config["activations"].get("selected_layers", "auto"),
                    requested_positions=list(config["activations"].get("positions", [])),
                )
                record.update(activation_info)
                if not first_activation_shapes_printed:
                    print(f"Selected layers: {activation_info['selected_layers']}")
                    print(f"Returned hidden states: {activation_info['num_returned_hidden_states']}")
                    print(f"Example hidden-state tensor shapes: {activation_info['shapes']}")
                    first_activation_shapes_printed = True

            write_jsonl_line(f, record)
            records.append(record)

    summary = summarize_generations(records)
    summary_path = output_dir / "generation_summary.json"
    write_json(summary_path, summary)
    print(f"Wrote generations: {generations_path}")
    print(f"Wrote generation summary: {summary_path}")
    print(f"Generated examples: {summary['num_examples']}")
    print(f"Parse success rate: {summary['parse_success_rate']:.3f}")
    print(f"Model accuracy, all generated examples: {summary['model_accuracy_all']:.3f}")
    print(f"Model accuracy, parsed examples: {summary['model_accuracy_parsed']:.3f}")
    print(f"Parsed answer distribution: {summary['parsed_answer_distribution']}")
    print(f"Correct label distribution: {summary['correct_label_distribution']}")
    if not args.skip_activations:
        print(f"Wrote activations: {activation_dir}")


if __name__ == "__main__":
    main()
