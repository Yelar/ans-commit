#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.io import ensure_dir, ensure_parent_dir, read_jsonl, resolve_path, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize robustness ablations for the workshop paper.")
    parser.add_argument("--baseline-dir", default="outputs/runs/milestone3")
    parser.add_argument("--permuted-dir", default="outputs/runs/milestone3_option_permuted")
    parser.add_argument("--second-model-dir", default="outputs/runs/milestone3_qwen25_3b")
    parser.add_argument("--output-json", default="outputs/runs/robustness_summary.json")
    parser.add_argument("--output-prefix", default="figures/robustness_prompt_last_probe")
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_probe_row(run_dir: Path, layer: int, position: str, target: str) -> dict[str, Any] | None:
    csv_path = run_dir / "probe_grid_results.csv"
    if not csv_path.exists():
        return None
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("status") != "ok":
                continue
            if int(row["layer"]) == layer and row["position"] == position and row["target"] == target:
                out: dict[str, Any] = dict(row)
                for key in [
                    "accuracy",
                    "accuracy_std",
                    "majority_baseline",
                    "majority_baseline_std",
                    "shuffled_baseline",
                    "shuffled_baseline_std",
                ]:
                    out[key] = float(out[key]) if out.get(key) not in {None, "", "None"} else None
                for key in ["num_examples", "train_size", "test_size", "n_repeats"]:
                    out[key] = int(float(out[key])) if out.get(key) not in {None, "", "None"} else None
                return out
    return None


def _load_best_early_row(run_dir: Path, target: str) -> dict[str, Any] | None:
    csv_path = run_dir / "probe_grid_results.csv"
    early_positions = {"prompt_last", "gen_first", "reasoning_25pct", "reasoning_50pct", "reasoning_75pct"}
    if not csv_path.exists():
        return None
    best: dict[str, Any] | None = None
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("status") != "ok" or row.get("target") != target or row.get("position") not in early_positions:
                continue
            acc = float(row["accuracy"])
            if best is None or acc > float(best["accuracy"]):
                best = dict(row)
                best["accuracy"] = acc
                best["majority_baseline"] = float(row["majority_baseline"])
                best["shuffled_baseline"] = float(row["shuffled_baseline"])
                best["layer"] = int(row["layer"])
                best["num_examples"] = int(row["num_examples"])
    return best


def _parse_rate_from_generations(run_dir: Path) -> dict[str, Any]:
    summary = _load_json(run_dir / "generation_summary.json")
    if summary:
        return summary
    path = run_dir / "generations.jsonl"
    if not path.exists():
        return {}
    rows = read_jsonl(path)
    parsed = [row for row in rows if row.get("parse_success")]
    return {
        "num_examples": len(rows),
        "parse_success_rate": len(parsed) / len(rows) if rows else None,
        "model_accuracy_all": sum(bool(row.get("is_correct")) for row in rows) / len(rows) if rows else None,
        "model_accuracy_parsed": (
            sum(bool(row.get("is_correct")) for row in parsed) / len(parsed) if parsed else None
        ),
    }


def main() -> None:
    args = parse_args()
    runs = {
        "qwen3_original": resolve_path(args.baseline_dir),
        "qwen3_option_permuted": resolve_path(args.permuted_dir),
        "qwen25_3b_original": resolve_path(args.second_model_dir),
    }
    summary: dict[str, Any] = {}
    for name, run_dir in runs.items():
        summary[name] = {
            "run_dir": str(run_dir),
            "generation": _parse_rate_from_generations(run_dir),
            "l30_prompt_last_model_answer": _load_probe_row(
                run_dir=run_dir,
                layer=30,
                position="prompt_last",
                target="model_final_answer",
            ),
            "best_early_model_answer": _load_best_early_row(run_dir=run_dir, target="model_final_answer"),
        }
    output_json = resolve_path(args.output_json)
    write_json(output_json, summary)

    os.environ.setdefault("MPLCONFIGDIR", str(ensure_dir(ROOT / ".cache" / "matplotlib")))
    import matplotlib.pyplot as plt
    import numpy as np

    labels = []
    accuracies = []
    majorities = []
    shuffled = []
    for name, payload in summary.items():
        row = payload.get("l30_prompt_last_model_answer")
        if row is None:
            continue
        labels.append(name.replace("_", "\n"))
        accuracies.append(row["accuracy"])
        majorities.append(row["majority_baseline"])
        shuffled.append(row["shuffled_baseline"])

    if labels:
        x = np.arange(len(labels))
        width = 0.24
        fig, ax = plt.subplots(figsize=(max(7, 1.9 * len(labels)), 4.4))
        ax.bar(x - width, accuracies, width, label="probe", color="#2a9d8f")
        ax.bar(x, majorities, width, label="majority", color="#8d99ae")
        ax.bar(x + width, shuffled, width, label="shuffled", color="#6d597a")
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("Accuracy")
        ax.set_title("Prompt-last model-answer probe robustness")
        ax.set_xticks(x, labels=labels)
        ax.legend(frameon=False, ncols=3)
        for xpos, value in zip(x - width, accuracies):
            ax.text(xpos, value + 0.015, f"{value:.2f}", ha="center", va="bottom", fontsize=9)
        fig.tight_layout()
        output_prefix = resolve_path(args.output_prefix)
        ensure_parent_dir(output_prefix)
        fig.savefig(output_prefix.with_suffix(".png"), dpi=180)
        fig.savefig(output_prefix.with_suffix(".pdf"))
        print(f"Wrote robustness figure: {output_prefix.with_suffix('.png')}")
        print(f"Wrote robustness figure: {output_prefix.with_suffix('.pdf')}")

    print(f"Wrote robustness summary: {output_json}")
    for name, payload in summary.items():
        gen = payload.get("generation") or {}
        row = payload.get("l30_prompt_last_model_answer")
        best = payload.get("best_early_model_answer")
        print(f"{name}: n={gen.get('num_examples')} parse={gen.get('parse_success_rate')}")
        if row:
            print(
                f"  l30_prompt_last acc={row['accuracy']:.3f} "
                f"maj={row['majority_baseline']:.3f} shuffled={row['shuffled_baseline']:.3f}"
            )
        if best:
            print(
                f"  best early: l{best['layer']} {best['position']} acc={best['accuracy']:.3f} "
                f"maj={best['majority_baseline']:.3f} shuffled={best['shuffled_baseline']:.3f}"
            )


if __name__ == "__main__":
    main()
