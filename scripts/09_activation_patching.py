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
    run_activation_patching_site,
    train_probe_direction_bundle,
    write_patching_outputs,
)
from src.models.load_model import load_tokenizer_and_model
from src.utils.io import ensure_dir, load_yaml, resolve_path
from src.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run held-out activation patching robustness tests.")
    parser.add_argument("--config", required=True, help="Path to milestone YAML config.")
    parser.add_argument("--site", action="append", default=None, help="Run only named site(s). Can be passed repeatedly.")
    parser.add_argument("--patch-mode", action="append", default=None, help="Patch mode. Defaults to full_vector and probe_subspace.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override patching.batch_size.")
    parser.add_argument("--max-eval-examples", type=int, default=None, help="Override patching.max_eval_examples.")
    parser.add_argument("--sources-per-label", type=int, default=None, help="Override patching.sources_per_label.")
    parser.add_argument("--output-dir", default=None, help="Override patching.output_dir.")
    return parser.parse_args()


def _sites_from_config(config: dict) -> list[CausalSite]:
    patching_cfg = config.get("patching", {})
    site_rows = patching_cfg.get("sites") or config.get("causal", {}).get("sites") or []
    sites = [CausalSite(name=row["name"], layer=int(row["layer"]), position=row["position"]) for row in site_rows]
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

    patching_cfg = config.get("patching", {})
    causal_cfg = config.get("causal", {})
    target = patching_cfg.get("target", causal_cfg.get("target", "model_final_answer"))
    test_size = float(patching_cfg.get("test_size", causal_cfg.get("test_size", config["probe"].get("test_size", 0.25))))
    batch_size = int(args.batch_size or patching_cfg.get("batch_size", 2))
    max_eval_examples = args.max_eval_examples
    if max_eval_examples is None:
        max_eval_examples = patching_cfg.get("max_eval_examples", causal_cfg.get("max_eval_examples"))
    if max_eval_examples is not None:
        max_eval_examples = int(max_eval_examples)
    sources_per_label = int(args.sources_per_label or patching_cfg.get("sources_per_label", 1))
    patch_modes = list(args.patch_mode or patching_cfg.get("patch_modes", ["full_vector", "probe_subspace"]))

    sites = _sites_from_config(config)
    if args.site:
        selected = set(args.site)
        sites = [site for site in sites if site.name in selected]
        missing = selected - {site.name for site in sites}
        if missing:
            raise ValueError(f"Requested unknown patching site(s): {sorted(missing)}")

    default_output = Path(config["generation"]["output_dir"]) / "activation_patching"
    output_dir = ensure_dir(resolve_path(args.output_dir or patching_cfg.get("output_dir", default_output)))
    generation_path = resolve_path(Path(config["generation"]["output_dir"]) / "generations.jsonl")
    activation_dir = resolve_path(Path(config["generation"]["output_dir"]) / "activations")

    print(f"Loading activations from {activation_dir}")
    payloads = load_activation_payloads(activation_dir)
    print(f"Loaded activation payloads: {len(payloads)}")
    print("Loading model/tokenizer for patching forwards")
    model, tokenizer, load_info = load_tokenizer_and_model(config)
    print(f"Model loaded: {load_info}")
    print(f"Patching target: {target}")
    print(f"Sites: {[site.name for site in sites]}")
    print(f"Patch modes: {patch_modes}")
    print(f"Batch size: {batch_size}")
    print(f"Max eval examples per site: {max_eval_examples}")
    print(f"Sources per label: {sources_per_label}")

    all_records = []
    all_summary_rows = []
    metadata = {
        "target": target,
        "seed": seed,
        "test_size": test_size,
        "batch_size": batch_size,
        "max_eval_examples": max_eval_examples,
        "sources_per_label": sources_per_label,
        "patch_modes": patch_modes,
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
        records, summary_rows, site_metadata = run_activation_patching_site(
            model=model,
            tokenizer=tokenizer,
            generation_path=generation_path,
            payloads=payloads,
            direction_bundle=bundle,
            patch_modes=patch_modes,
            batch_size=batch_size,
            sources_per_label=sources_per_label,
            seed=seed,
        )
        metadata["sites"].append(site_metadata)
        all_records.extend(records)
        all_summary_rows.extend(summary_rows)
        print(
            f"  eval_items={site_metadata['num_eval_items']} patch_pairs={site_metadata['num_patch_pairs']} "
            f"skips={site_metadata['skip_counts']}"
        )
        for row in summary_rows:
            print(
                f"  {row['site']} {row['patch_mode']} {row['pair_type']} "
                f"n={row['n']} mean_delta_source={row['mean_delta_source_margin']:.4f} "
                f"sem={row['sem_delta_source_margin']:.4f} flip_to_source={row['frac_flipped_to_source']:.3f}"
            )

    write_patching_outputs(output_dir=output_dir, records=all_records, summary_rows=all_summary_rows, metadata=metadata)
    print(f"\nWrote activation patching outputs to {output_dir}")
    print(f"Total patch records: {len(all_records)}")
    print(f"Summary rows: {len(all_summary_rows)}")


if __name__ == "__main__":
    main()
