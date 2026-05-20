#!/usr/bin/env python
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.causal_interventions import (
    CausalSite,
    load_activation_payloads,
    run_causal_site,
    train_probe_direction_bundle,
    write_causal_outputs,
)
from src.models.load_model import load_tokenizer_and_model
from src.utils.io import ensure_dir, load_yaml, resolve_path
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run probe-direction causal interventions on held-out examples.")
    parser.add_argument("--config", required=True, help="Path to milestone YAML config.")
    parser.add_argument("--max-eval-examples", type=int, default=None, help="Override causal.max_eval_examples.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override causal.batch_size.")
    parser.add_argument("--site", action="append", default=None, help="Run only named site(s). Can be passed repeatedly.")
    parser.add_argument("--alpha-std", action="append", type=float, default=None, help="Override causal.alpha_stds. Can be passed repeatedly.")
    parser.add_argument("--mode", action="append", default=None, help="Override causal.modes. Can be passed repeatedly.")
    parser.add_argument("--output-dir", default=None, help="Override causal.output_dir.")
    return parser.parse_args()


def _load_sites(causal_cfg: dict) -> list[CausalSite]:
    sites = []
    for row in causal_cfg.get("sites", []):
        sites.append(CausalSite(name=row["name"], layer=int(row["layer"]), position=row["position"]))
    if not sites:
        sites = [
            CausalSite(name="l30_prompt_last", layer=30, position="prompt_last"),
            CausalSite(name="l24_gen_first", layer=24, position="gen_first"),
            CausalSite(name="l30_pre_final_answer", layer=30, position="pre_final_answer"),
        ]
    return sites


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    config = load_yaml(resolve_path(args.config))
    seed = int(config["probe"].get("seed", 0))
    set_seed(seed)

    causal_cfg = config.get("causal", {})
    target = causal_cfg.get("target", "model_final_answer")
    batch_size = int(args.batch_size or causal_cfg.get("batch_size", 2))
    max_eval_examples = args.max_eval_examples
    if max_eval_examples is None:
        max_eval_examples = causal_cfg.get("max_eval_examples")
    if max_eval_examples is not None:
        max_eval_examples = int(max_eval_examples)
    alpha_stds = [float(x) for x in (args.alpha_std or causal_cfg.get("alpha_stds", [1.0, 2.0]))]
    modes = list(args.mode or causal_cfg.get("modes", ["probe_toward", "probe_away", "random_toward", "shuffled_toward"]))
    test_size = float(causal_cfg.get("test_size", config["probe"].get("test_size", 0.25)))

    sites = _load_sites(causal_cfg)
    if args.site:
        selected = set(args.site)
        sites = [site for site in sites if site.name in selected]
        missing = selected - {site.name for site in sites}
        if missing:
            raise ValueError(f"Requested unknown causal site(s): {sorted(missing)}")

    output_dir = ensure_dir(resolve_path(args.output_dir or causal_cfg.get("output_dir", Path(config["generation"]["output_dir"]) / "causal")))
    generation_path = resolve_path(Path(config["generation"]["output_dir"]) / "generations.jsonl")
    activation_dir = resolve_path(Path(config["generation"]["output_dir"]) / "activations")

    print(f"Loading activations from {activation_dir}")
    payloads = load_activation_payloads(activation_dir)
    print(f"Loaded activation payloads: {len(payloads)}")
    print("Loading model/tokenizer for causal forwards")
    model, tokenizer, load_info = load_tokenizer_and_model(config)
    print(f"Model loaded: {load_info}")
    print(f"Causal target: {target}")
    print(f"Sites: {[site.name for site in sites]}")
    print(f"Alpha stds: {alpha_stds}")
    print(f"Modes: {modes}")
    print(f"Batch size: {batch_size}")
    print(f"Max eval examples per site: {max_eval_examples}")

    all_records = []
    all_summary_rows = []
    metadata = {
        "target": target,
        "seed": seed,
        "test_size": test_size,
        "batch_size": batch_size,
        "max_eval_examples": max_eval_examples,
        "alpha_stds": alpha_stds,
        "modes": modes,
        "model_load_info": load_info,
        "sites": [],
    }

    for site in sites:
        print(f"\nTraining probe directions for site={site.name} layer={site.layer} position={site.position}")
        bundle = train_probe_direction_bundle(
            payloads=payloads,
            site=site,
            target=target,
            test_size=test_size,
            seed=seed,
            max_eval_examples=max_eval_examples,
        )
        print(
            f"  train={bundle['num_train']} eval_ids={bundle['num_eval']} "
            f"train_labels={bundle['train_label_distribution']} eval_labels={bundle['eval_label_distribution']}"
        )
        records, summary_rows, site_metadata = run_causal_site(
            model=model,
            tokenizer=tokenizer,
            generation_path=generation_path,
            direction_bundle=bundle,
            alpha_stds=alpha_stds,
            modes=modes,
            batch_size=batch_size,
        )
        metadata["sites"].append(site_metadata)
        all_records.extend(records)
        all_summary_rows.extend(summary_rows)
        print(f"  eval_items={site_metadata['num_eval_items']} skips={site_metadata['skip_counts']}")
        for row in summary_rows:
            print(
                f"  {row['site']} {row['mode']} alpha={row['alpha_std']:.2f} "
                f"n={row['n']} mean_delta_margin={row['mean_delta_margin']:.4f} "
                f"sem={row['sem_delta_margin']:.4f} frac_pos={row['frac_delta_margin_positive']:.3f}"
            )

    write_causal_outputs(output_dir=output_dir, records=all_records, summary_rows=all_summary_rows, metadata=metadata)
    print(f"\nWrote causal outputs to {output_dir}")
    print(f"Total intervention records: {len(all_records)}")
    print(f"Summary rows: {len(all_summary_rows)}")


if __name__ == "__main__":
    main()
