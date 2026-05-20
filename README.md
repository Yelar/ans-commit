# Decodable but Not Decisive?

Code and paper draft for:

**Decodable but Not Decisive? A Causal Stress Test of Early Answer Representations During Chain-of-Thought Reasoning**

This project studies whether a model's final multiple-choice answer is linearly decodable from hidden states before the answer is written, and whether those answer-bearing hidden states are behaviorally relevant under intervention.

## What Is In This Repo

- `src/`: data loading, prompting, generation, activation extraction, probes, and causal intervention utilities.
- `scripts/`: runnable experiment scripts.
- `configs/`: YAML configs for milestone runs, option permutation, and the Qwen2.5 ablation.
- `figures/`: paper figures generated from completed runs.
- `paper/`: current workshop-paper draft.

Generated datasets, model outputs, hidden-state tensors, local caches, and the virtual environment are intentionally not tracked. Recreate them with the scripts below.

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

If `venv` is unavailable, `virtualenv --system-site-packages .venv` also works.

## Main Pipeline

Prepare MMLU examples:

```bash
.venv/bin/python scripts/01_prepare_mmlu.py --config configs/milestone3.yaml
```

Generate chain-of-thought completions and cache selected activations:

```bash
.venv/bin/python scripts/02_generate_and_cache.py --config configs/milestone3.yaml
```

Train the probe grid and render heatmaps:

```bash
.venv/bin/python scripts/05_train_probe_grid.py --config configs/milestone3.yaml
.venv/bin/python scripts/06_make_probe_heatmap.py --config configs/milestone3.yaml --target model_final_answer
.venv/bin/python scripts/06_make_probe_heatmap.py --config configs/milestone3.yaml --target correct_label
```

Run causal probe-direction interventions:

```bash
.venv/bin/python scripts/07_causal_probe_direction.py --config configs/milestone3.yaml
.venv/bin/python scripts/08_make_causal_figure.py --config configs/milestone3.yaml
```

Run activation patching:

```bash
.venv/bin/python scripts/09_activation_patching.py --config configs/milestone3.yaml
.venv/bin/python scripts/10_make_patching_figure.py --config configs/milestone3.yaml
```

## Robustness Checks

Create and run the option-permutation control:

```bash
.venv/bin/python scripts/12_make_option_permutation_control.py \
  --input data/processed/milestone3_mmlu_all_test.jsonl \
  --output data/processed/milestone3_mmlu_option_permuted_seed1.jsonl \
  --summary data/processed/milestone3_mmlu_option_permuted_seed1_summary.json \
  --seed 1

.venv/bin/python scripts/02_generate_and_cache.py --config configs/milestone3_option_permuted.yaml
.venv/bin/python scripts/05_train_probe_grid.py --config configs/milestone3_option_permuted_keycells.yaml
```

Run the Qwen2.5-3B-Instruct ablation:

```bash
.venv/bin/python scripts/02_generate_and_cache.py --config configs/milestone3_qwen25_3b.yaml
.venv/bin/python scripts/05_train_probe_grid.py --config configs/milestone3_qwen25_3b_keycells.yaml
```

Summarize robustness results:

```bash
.venv/bin/python scripts/13_make_robustness_summary.py
```

## Notes

- Dataset: `cais/mmlu`.
- Main model: `Qwen/Qwen3-4B`.
- Fallback/ablation model: `Qwen/Qwen2.5-3B-Instruct`.
- Generation uses greedy decoding with `max_new_tokens=1024` plus a stopping criterion for `Final answer: <letter>`.
- Activations are extracted with a second teacher-forced forward pass over `prompt + generated_text`.
- Hidden-state index `0` is the embedding state; later indices are transformer block outputs.

The results should be interpreted narrowly: linear decodability is evidence for answer-bearing information in hidden states, not by itself evidence that those states are behaviorally decisive.
