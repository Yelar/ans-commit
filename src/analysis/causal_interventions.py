from __future__ import annotations

import csv
import json
import math
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.analysis.parse_answers import find_answer_spans
from src.models.load_model import get_model_input_device
from src.utils.io import ensure_parent_dir, read_jsonl, write_json, write_jsonl

LABELS = ["A", "B", "C", "D"]


@dataclass(frozen=True)
class CausalSite:
    name: str
    layer: int
    position: str


@dataclass
class EvalItem:
    example_id: str
    subject: str
    label: str
    correct_label: str
    input_ids: list[int]
    answer_token_idx: int
    logit_token_idx: int
    site_token_idx: int
    candidate_token_ids: list[int]


@dataclass
class PatchPair:
    target: EvalItem
    source_id: str
    source_label: str
    pair_type: str
    patch_mode: str
    replacement: torch.Tensor


def load_activation_payloads(activation_dir: str | Path) -> list[dict[str, Any]]:
    payloads = []
    for path in sorted(Path(activation_dir).glob("*.pt")):
        payload = torch.load(path, map_location="cpu")
        payload["_path"] = str(path)
        payloads.append(payload)
    return payloads


def train_probe_direction_bundle(
    payloads: list[dict[str, Any]],
    site: CausalSite,
    target: str,
    test_size: float,
    seed: int,
    max_eval_examples: int | None = None,
) -> dict[str, Any]:
    """Train a linear probe and return held-out ids plus class directions.

    Directions are trained only on the train split. Evaluation examples are held
    out from the probe fit to avoid using a memorized direction for intervention.
    """
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.multiclass import OneVsRestClassifier

    xs: list[np.ndarray] = []
    ys: list[str] = []
    ids: list[str] = []
    for payload in payloads:
        label = payload.get(target)
        if label not in LABELS:
            continue
        hidden_by_position = payload.get("hidden_states", {})
        if site.position not in hidden_by_position:
            continue
        selected_layers = list(payload.get("selected_layers", []))
        if site.layer not in selected_layers:
            continue
        layer_idx = selected_layers.index(site.layer)
        xs.append(hidden_by_position[site.position][layer_idx].numpy().astype(np.float32))
        ys.append(label)
        ids.append(payload["example_id"])

    if len(xs) < 20:
        raise ValueError(f"Too few examples for causal site {site.name}: {len(xs)}")

    x = np.stack(xs).astype(np.float32)
    y = np.array(ys)
    indices = np.arange(len(y))
    counts = Counter(y.tolist())
    stratify = y if min(counts.values()) >= 2 else None
    train_idx, eval_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
        stratify=stratify,
    )
    if max_eval_examples is not None and max_eval_examples > 0 and len(eval_idx) > max_eval_examples:
        rng = np.random.default_rng(seed)
        eval_idx = np.array(sorted(rng.choice(eval_idx, size=max_eval_examples, replace=False)))

    base_clf = LogisticRegression(
        max_iter=500,
        random_state=seed,
        solver="liblinear",
        dual=len(train_idx) < x.shape[1],
    )
    clf = OneVsRestClassifier(base_clf)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(x[train_idx], y[train_idx])

    rng = np.random.default_rng(seed + 10_000 + site.layer)
    shuffled_y_train = rng.permutation(y[train_idx])
    shuffled_clf = OneVsRestClassifier(
        LogisticRegression(
            max_iter=500,
            random_state=seed,
            solver="liblinear",
            dual=len(train_idx) < x.shape[1],
        )
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        shuffled_clf.fit(x[train_idx], shuffled_y_train)

    probe_dirs, projection_stds, probe_norms = _directions_from_classifier(clf, x[train_idx])
    shuffled_dirs, _, shuffled_norms = _directions_from_classifier(shuffled_clf, x[train_idx])

    random_dirs = {}
    for label in LABELS:
        vec = rng.normal(size=x.shape[1]).astype(np.float32)
        random_dirs[label] = _unit(vec)

    return {
        "site": {"name": site.name, "layer": site.layer, "position": site.position},
        "target": target,
        "train_ids": [ids[i] for i in train_idx],
        "eval_ids": [ids[i] for i in eval_idx],
        "num_train": int(len(train_idx)),
        "num_eval": int(len(eval_idx)),
        "train_label_distribution": dict(Counter(y[train_idx].tolist())),
        "eval_label_distribution": dict(Counter(y[eval_idx].tolist())),
        "probe_dirs": probe_dirs,
        "shuffled_dirs": shuffled_dirs,
        "random_dirs": random_dirs,
        "projection_stds": projection_stds,
        "probe_direction_norms": probe_norms,
        "shuffled_direction_norms": shuffled_norms,
    }


def _directions_from_classifier(clf: Any, x_train: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, float]]:
    classes = list(clf.classes_)
    coefs = np.stack([est.coef_[0].astype(np.float32) for est in clf.estimators_])
    dirs: dict[str, np.ndarray] = {}
    stds: dict[str, float] = {}
    norms: dict[str, float] = {}
    for label in LABELS:
        if label not in classes:
            continue
        idx = classes.index(label)
        other = np.delete(coefs, idx, axis=0)
        raw = coefs[idx] - other.mean(axis=0)
        norms[label] = float(np.linalg.norm(raw))
        direction = _unit(raw)
        dirs[label] = direction
        projection = x_train @ direction
        std = float(np.std(projection))
        stds[label] = std if std > 1e-6 else 1.0
    return dirs, stds, norms


def _unit(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm <= 1e-8:
        raise ValueError("Cannot normalize near-zero direction")
    return (vec / norm).astype(np.float32)


def build_eval_items(
    tokenizer,
    generation_path: str | Path,
    eval_ids: set[str],
    site: CausalSite,
    target: str,
) -> tuple[list[EvalItem], dict[str, int]]:
    rows = read_jsonl(generation_path)
    skip_counts = Counter()
    items: list[EvalItem] = []
    for row in rows:
        example_id = row.get("id")
        if example_id not in eval_ids:
            continue
        label = row.get(target)
        if label not in LABELS:
            skip_counts["missing_target_label"] += 1
            continue
        positions = row.get("positions") or {}
        answer_token_idx = positions.get("answer_letter")
        site_token_idx = positions.get(site.position)
        if answer_token_idx is None:
            skip_counts["missing_answer_letter"] += 1
            continue
        if site_token_idx is None:
            skip_counts["missing_site_position"] += 1
            continue
        if int(answer_token_idx) <= 0:
            skip_counts["invalid_answer_idx"] += 1
            continue
        input_ids = list(row["prompt_token_ids"]) + list(row["generated_token_ids"])
        if int(answer_token_idx) >= len(input_ids) or int(site_token_idx) >= len(input_ids):
            skip_counts["position_out_of_bounds"] += 1
            continue
        candidate_ids = _candidate_token_ids(
            tokenizer=tokenizer,
            prompt=row["prompt"],
            generated_text=row["generated_text"],
            answer_token_idx=int(answer_token_idx),
            actual_token_id=int(input_ids[int(answer_token_idx)]),
            actual_label=label,
        )
        if candidate_ids is None:
            skip_counts["candidate_token_failure"] += 1
            continue
        items.append(
            EvalItem(
                example_id=example_id,
                subject=row["subject"],
                label=label,
                correct_label=row.get("correct_label"),
                input_ids=input_ids,
                answer_token_idx=int(answer_token_idx),
                logit_token_idx=int(answer_token_idx) - 1,
                site_token_idx=int(site_token_idx),
                candidate_token_ids=candidate_ids,
            )
        )
    return items, dict(skip_counts)


def _candidate_token_ids(
    tokenizer,
    prompt: str,
    generated_text: str,
    answer_token_idx: int,
    actual_token_id: int,
    actual_label: str,
) -> list[int] | None:
    _, letter_span, _, _ = find_answer_spans(generated_text)
    if letter_span is None:
        return None

    prefix = prompt + generated_text[: letter_span[0]]
    candidate_ids: list[int] = []
    for label in LABELS:
        encoded = tokenizer(prefix + label, add_special_tokens=True)["input_ids"]
        if len(encoded) <= answer_token_idx:
            return None
        candidate_ids.append(int(encoded[answer_token_idx]))

    actual_idx = LABELS.index(actual_label)
    if candidate_ids[actual_idx] != actual_token_id:
        fallback = _fixed_final_answer_token_ids(tokenizer)
        if fallback and fallback[actual_idx] == actual_token_id:
            return fallback
        return None
    return candidate_ids


def _fixed_final_answer_token_ids(tokenizer) -> list[int] | None:
    ids = []
    for label in LABELS:
        encoded = tokenizer(f"\nFinal answer: {label}", add_special_tokens=False)["input_ids"]
        if not encoded:
            return None
        ids.append(int(encoded[-1]))
    return ids


def run_causal_site(
    model,
    tokenizer,
    generation_path: str | Path,
    direction_bundle: dict[str, Any],
    alpha_stds: list[float],
    modes: list[str],
    batch_size: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    site_info = direction_bundle["site"]
    site = CausalSite(
        name=site_info["name"],
        layer=int(site_info["layer"]),
        position=site_info["position"],
    )
    target = direction_bundle["target"]
    items, skip_counts = build_eval_items(
        tokenizer=tokenizer,
        generation_path=generation_path,
        eval_ids=set(direction_bundle["eval_ids"]),
        site=site,
        target=target,
    )
    items = sorted(items, key=lambda item: len(item.input_ids))

    probe_dirs = direction_bundle["probe_dirs"]
    shuffled_dirs = direction_bundle["shuffled_dirs"]
    random_dirs = direction_bundle["random_dirs"]
    projection_stds = direction_bundle["projection_stds"]

    records: list[dict[str, Any]] = []
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        baseline_logits = _run_forward_candidate_logits(
            model=model,
            batch=batch,
            layer=site.layer,
            deltas=None,
        )
        baseline_margins = _margins(baseline_logits, [item.label for item in batch])
        baseline_answer_logits = _answer_logits(baseline_logits, [item.label for item in batch])

        for alpha_std in alpha_stds:
            for mode in modes:
                deltas = _make_deltas(
                    batch=batch,
                    mode=mode,
                    alpha_std=float(alpha_std),
                    probe_dirs=probe_dirs,
                    shuffled_dirs=shuffled_dirs,
                    random_dirs=random_dirs,
                    projection_stds=projection_stds,
                )
                after_logits = _run_forward_candidate_logits(
                    model=model,
                    batch=batch,
                    layer=site.layer,
                    deltas=deltas,
                )
                after_margins = _margins(after_logits, [item.label for item in batch])
                after_answer_logits = _answer_logits(after_logits, [item.label for item in batch])
                for idx, item in enumerate(batch):
                    records.append(
                        {
                            "example_id": item.example_id,
                            "subject": item.subject,
                            "target": target,
                            "target_label": item.label,
                            "correct_label": item.correct_label,
                            "site": site.name,
                            "layer": site.layer,
                            "position": site.position,
                            "mode": mode,
                            "alpha_std": float(alpha_std),
                            "baseline_margin": float(baseline_margins[idx]),
                            "after_margin": float(after_margins[idx]),
                            "delta_margin": float(after_margins[idx] - baseline_margins[idx]),
                            "baseline_answer_logit": float(baseline_answer_logits[idx]),
                            "after_answer_logit": float(after_answer_logits[idx]),
                            "delta_answer_logit": float(after_answer_logits[idx] - baseline_answer_logits[idx]),
                            "answer_token_idx": item.answer_token_idx,
                            "site_token_idx": item.site_token_idx,
                            "seq_len": len(item.input_ids),
                        }
                    )

    summary_rows = summarize_causal_records(records)
    metadata = {
        "site": site_info,
        "target": target,
        "num_train": direction_bundle["num_train"],
        "num_eval_ids": direction_bundle["num_eval"],
        "num_eval_items": len(items),
        "skip_counts": skip_counts,
        "train_label_distribution": direction_bundle["train_label_distribution"],
        "eval_label_distribution": direction_bundle["eval_label_distribution"],
        "projection_stds": {k: float(v) for k, v in projection_stds.items()},
        "probe_direction_norms": direction_bundle["probe_direction_norms"],
        "shuffled_direction_norms": direction_bundle["shuffled_direction_norms"],
    }
    return records, summary_rows, metadata


def _make_deltas(
    batch: list[EvalItem],
    mode: str,
    alpha_std: float,
    probe_dirs: dict[str, np.ndarray],
    shuffled_dirs: dict[str, np.ndarray],
    random_dirs: dict[str, np.ndarray],
    projection_stds: dict[str, float],
) -> torch.Tensor:
    deltas = []
    for item in batch:
        if mode == "probe_toward":
            direction = probe_dirs[item.label]
            sign = 1.0
        elif mode == "probe_away":
            direction = probe_dirs[item.label]
            sign = -1.0
        elif mode == "random_toward":
            direction = random_dirs[item.label]
            sign = 1.0
        elif mode == "shuffled_toward":
            direction = shuffled_dirs[item.label]
            sign = 1.0
        else:
            raise ValueError(f"Unknown intervention mode {mode!r}")
        alpha = float(alpha_std) * float(projection_stds[item.label])
        deltas.append(torch.tensor(sign * alpha * direction, dtype=torch.float32))
    return torch.stack(deltas, dim=0)


def _run_forward_candidate_logits(
    model,
    batch: list[EvalItem],
    layer: int,
    deltas: torch.Tensor | None,
) -> torch.Tensor:
    device = get_model_input_device(model)
    max_len = max(len(item.input_ids) for item in batch)
    pad_id = 0
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
    for row, item in enumerate(batch):
        ids = torch.tensor(item.input_ids, dtype=torch.long, device=device)
        input_ids[row, : len(item.input_ids)] = ids
        attention_mask[row, : len(item.input_ids)] = 1

    handle = None
    if deltas is not None:
        module = _module_for_hidden_state_index(model, layer)
        site_positions = torch.tensor([item.site_token_idx for item in batch], dtype=torch.long)

        def hook_fn(_module, _inputs, output):
            if isinstance(output, tuple):
                hidden = output[0].clone()
                rest = output[1:]
                replacement = _add_deltas(hidden, site_positions, deltas)
                return (replacement,) + rest
            hidden = output.clone()
            return _add_deltas(hidden, site_positions, deltas)

        handle = module.register_forward_hook(hook_fn)

    try:
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        if handle is not None:
            handle.remove()

    batch_idx = torch.arange(len(batch), device=outputs.logits.device)
    logit_positions = torch.tensor([item.logit_token_idx for item in batch], dtype=torch.long, device=outputs.logits.device)
    candidate_ids = torch.tensor([item.candidate_token_ids for item in batch], dtype=torch.long, device=outputs.logits.device)
    logits_at_position = outputs.logits[batch_idx, logit_positions, :]
    candidate_logits = logits_at_position.gather(dim=1, index=candidate_ids)
    return candidate_logits.detach().float().cpu()


def _add_deltas(hidden: torch.Tensor, site_positions: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
    positions = site_positions.to(hidden.device)
    delta = deltas.to(device=hidden.device, dtype=hidden.dtype)
    batch_idx = torch.arange(hidden.shape[0], device=hidden.device)
    hidden[batch_idx, positions, :] = hidden[batch_idx, positions, :] + delta
    return hidden


def _module_for_hidden_state_index(model, layer: int):
    base = getattr(model, "model", None)
    if base is None:
        raise AttributeError("Expected model.model on causal LM.")
    if layer == 0:
        return base.embed_tokens
    layers = getattr(base, "layers", None)
    if layers is None:
        raise AttributeError("Expected model.model.layers on causal LM.")
    block_idx = layer - 1
    if block_idx < 0 or block_idx >= len(layers):
        raise IndexError(f"Hidden-state index {layer} maps to missing block {block_idx}")
    return layers[block_idx]


def _margins(candidate_logits: torch.Tensor, labels: list[str]) -> np.ndarray:
    margins = []
    for row_idx, label in enumerate(labels):
        label_idx = LABELS.index(label)
        row = candidate_logits[row_idx]
        answer = row[label_idx]
        mask = torch.ones(len(LABELS), dtype=torch.bool)
        mask[label_idx] = False
        other = row[mask].max()
        margins.append(float(answer - other))
    return np.array(margins, dtype=np.float32)


def _answer_logits(candidate_logits: torch.Tensor, labels: list[str]) -> np.ndarray:
    values = []
    for row_idx, label in enumerate(labels):
        values.append(float(candidate_logits[row_idx, LABELS.index(label)]))
    return np.array(values, dtype=np.float32)


def summarize_causal_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int, str, str, float], list[dict[str, Any]]] = {}
    for record in records:
        key = (
            record["site"],
            int(record["layer"]),
            record["position"],
            record["mode"],
            float(record["alpha_std"]),
        )
        groups.setdefault(key, []).append(record)

    rows: list[dict[str, Any]] = []
    for (site, layer, position, mode, alpha_std), group in sorted(groups.items()):
        deltas = np.array([row["delta_margin"] for row in group], dtype=float)
        answer_deltas = np.array([row["delta_answer_logit"] for row in group], dtype=float)
        baseline_margins = np.array([row["baseline_margin"] for row in group], dtype=float)
        rows.append(
            {
                "site": site,
                "layer": layer,
                "position": position,
                "mode": mode,
                "alpha_std": alpha_std,
                "n": int(len(group)),
                "mean_baseline_margin": float(baseline_margins.mean()),
                "mean_delta_margin": float(deltas.mean()),
                "std_delta_margin": float(deltas.std(ddof=1)) if len(deltas) > 1 else 0.0,
                "sem_delta_margin": float(deltas.std(ddof=1) / math.sqrt(len(deltas))) if len(deltas) > 1 else 0.0,
                "median_delta_margin": float(np.median(deltas)),
                "frac_delta_margin_positive": float(np.mean(deltas > 0)),
                "mean_delta_answer_logit": float(answer_deltas.mean()),
                "std_delta_answer_logit": float(answer_deltas.std(ddof=1)) if len(answer_deltas) > 1 else 0.0,
            }
        )
    return rows


def write_causal_outputs(
    output_dir: str | Path,
    records: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> None:
    output_dir = Path(output_dir)
    records_path = output_dir / "causal_intervention_records.jsonl"
    summary_csv_path = output_dir / "causal_intervention_summary.csv"
    summary_json_path = output_dir / "causal_intervention_summary.json"
    metadata_path = output_dir / "causal_intervention_metadata.json"
    write_jsonl(records_path, records)
    write_json(summary_json_path, summary_rows)
    write_json(metadata_path, metadata)
    ensure_parent_dir(summary_csv_path)
    fieldnames = [
        "site",
        "layer",
        "position",
        "mode",
        "alpha_std",
        "n",
        "mean_baseline_margin",
        "mean_delta_margin",
        "std_delta_margin",
        "sem_delta_margin",
        "median_delta_margin",
        "frac_delta_margin_positive",
        "mean_delta_answer_logit",
        "std_delta_answer_logit",
    ]
    with summary_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def run_activation_patching_site(
    model,
    tokenizer,
    generation_path: str | Path,
    payloads: list[dict[str, Any]],
    direction_bundle: dict[str, Any],
    patch_modes: list[str],
    batch_size: int,
    sources_per_label: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    site_info = direction_bundle["site"]
    site = CausalSite(
        name=site_info["name"],
        layer=int(site_info["layer"]),
        position=site_info["position"],
    )
    target = direction_bundle["target"]
    eval_items, skip_counts = build_eval_items(
        tokenizer=tokenizer,
        generation_path=generation_path,
        eval_ids=set(direction_bundle["eval_ids"]),
        site=site,
        target=target,
    )
    payload_by_id = {payload["example_id"]: payload for payload in payloads}
    source_pools = _source_pools_by_label(
        payloads=payloads,
        train_ids=set(direction_bundle["train_ids"]),
        site=site,
        target=target,
    )
    pairs = _build_patch_pairs(
        eval_items=eval_items,
        payload_by_id=payload_by_id,
        source_pools=source_pools,
        site=site,
        target=target,
        patch_modes=patch_modes,
        directions=direction_bundle["probe_dirs"],
        sources_per_label=sources_per_label,
        seed=seed,
    )

    records: list[dict[str, Any]] = []
    pairs = sorted(pairs, key=lambda pair: len(pair.target.input_ids))
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start : start + batch_size]
        targets = [pair.target for pair in batch]
        baseline_logits = _run_forward_candidate_logits(
            model=model,
            batch=targets,
            layer=site.layer,
            deltas=None,
        )
        replacements = torch.stack([pair.replacement.float() for pair in batch], dim=0)
        after_logits = _run_forward_replacement_candidate_logits(
            model=model,
            batch=targets,
            layer=site.layer,
            replacements=replacements,
        )
        baseline_pred = baseline_logits.argmax(dim=1).numpy()
        after_pred = after_logits.argmax(dim=1).numpy()
        for idx, pair in enumerate(batch):
            target_label = pair.target.label
            source_label = pair.source_label
            target_margin_before = _margin_for_label(baseline_logits[idx], target_label)
            target_margin_after = _margin_for_label(after_logits[idx], target_label)
            source_margin_before = _margin_for_label(baseline_logits[idx], source_label)
            source_margin_after = _margin_for_label(after_logits[idx], source_label)
            records.append(
                {
                    "target_example_id": pair.target.example_id,
                    "source_example_id": pair.source_id,
                    "subject": pair.target.subject,
                    "site": site.name,
                    "layer": site.layer,
                    "position": site.position,
                    "target": target,
                    "target_label": target_label,
                    "source_label": source_label,
                    "pair_type": pair.pair_type,
                    "patch_mode": pair.patch_mode,
                    "baseline_target_margin": float(target_margin_before),
                    "after_target_margin": float(target_margin_after),
                    "delta_target_margin": float(target_margin_after - target_margin_before),
                    "baseline_source_margin": float(source_margin_before),
                    "after_source_margin": float(source_margin_after),
                    "delta_source_margin": float(source_margin_after - source_margin_before),
                    "baseline_pred": LABELS[int(baseline_pred[idx])],
                    "after_pred": LABELS[int(after_pred[idx])],
                    "flipped_to_source": bool(pair.pair_type == "different_label" and LABELS[int(after_pred[idx])] == source_label),
                    "flipped_off_target": bool(pair.pair_type == "different_label" and LABELS[int(after_pred[idx])] != target_label),
                    "answer_token_idx": pair.target.answer_token_idx,
                    "site_token_idx": pair.target.site_token_idx,
                    "seq_len": len(pair.target.input_ids),
                }
            )

    summary_rows = summarize_patching_records(records)
    metadata = {
        "site": site_info,
        "target": target,
        "num_train": direction_bundle["num_train"],
        "num_eval_ids": direction_bundle["num_eval"],
        "num_eval_items": len(eval_items),
        "num_patch_pairs": len(pairs),
        "skip_counts": skip_counts,
        "patch_modes": patch_modes,
        "sources_per_label": sources_per_label,
        "train_label_distribution": direction_bundle["train_label_distribution"],
        "eval_label_distribution": direction_bundle["eval_label_distribution"],
        "source_pool_sizes": {label: len(source_pools.get(label, [])) for label in LABELS},
    }
    return records, summary_rows, metadata


def _source_pools_by_label(
    payloads: list[dict[str, Any]],
    train_ids: set[str],
    site: CausalSite,
    target: str,
) -> dict[str, list[dict[str, Any]]]:
    pools: dict[str, list[dict[str, Any]]] = {label: [] for label in LABELS}
    for payload in payloads:
        if payload["example_id"] not in train_ids:
            continue
        label = payload.get(target)
        if label not in LABELS:
            continue
        if _hidden_vector_from_payload(payload, site) is None:
            continue
        pools[label].append(payload)
    return pools


def _build_patch_pairs(
    eval_items: list[EvalItem],
    payload_by_id: dict[str, dict[str, Any]],
    source_pools: dict[str, list[dict[str, Any]]],
    site: CausalSite,
    target: str,
    patch_modes: list[str],
    directions: dict[str, np.ndarray],
    sources_per_label: int,
    seed: int,
) -> list[PatchPair]:
    rng = np.random.default_rng(seed + site.layer * 17)
    pairs: list[PatchPair] = []
    for item in eval_items:
        target_payload = payload_by_id.get(item.example_id)
        if target_payload is None:
            continue
        target_hidden = _hidden_vector_from_payload(target_payload, site)
        if target_hidden is None:
            continue
        for source_label in LABELS:
            pool = source_pools.get(source_label, [])
            if not pool:
                continue
            sample_size = min(int(sources_per_label), len(pool))
            sampled = rng.choice(len(pool), size=sample_size, replace=False)
            for source_idx in sampled:
                source_payload = pool[int(source_idx)]
                source_hidden = _hidden_vector_from_payload(source_payload, site)
                if source_hidden is None:
                    continue
                pair_type = "same_label" if source_label == item.label else "different_label"
                for patch_mode in patch_modes:
                    replacement = _patch_replacement(
                        patch_mode=patch_mode,
                        target_hidden=target_hidden,
                        source_hidden=source_hidden,
                        target_label=item.label,
                        source_label=source_label,
                        directions=directions,
                    )
                    pairs.append(
                        PatchPair(
                            target=item,
                            source_id=source_payload["example_id"],
                            source_label=source_label,
                            pair_type=pair_type,
                            patch_mode=patch_mode,
                            replacement=replacement,
                        )
                    )
    return pairs


def _hidden_vector_from_payload(payload: dict[str, Any], site: CausalSite) -> torch.Tensor | None:
    hidden_by_position = payload.get("hidden_states", {})
    if site.position not in hidden_by_position:
        return None
    selected_layers = list(payload.get("selected_layers", []))
    if site.layer not in selected_layers:
        return None
    return hidden_by_position[site.position][selected_layers.index(site.layer)].detach().float().cpu()


def _patch_replacement(
    patch_mode: str,
    target_hidden: torch.Tensor,
    source_hidden: torch.Tensor,
    target_label: str,
    source_label: str,
    directions: dict[str, np.ndarray],
) -> torch.Tensor:
    if patch_mode == "full_vector":
        return source_hidden.detach().float().cpu()
    if patch_mode == "probe_subspace":
        target_dir = torch.tensor(directions[target_label], dtype=torch.float32)
        source_dir = torch.tensor(directions[source_label], dtype=torch.float32)
        target_component = torch.dot(target_hidden.float(), target_dir) * target_dir
        source_component = torch.dot(source_hidden.float(), source_dir) * source_dir
        return (target_hidden.float() - target_component + source_component).detach().cpu()
    raise ValueError(f"Unknown patch_mode {patch_mode!r}")


def _run_forward_replacement_candidate_logits(
    model,
    batch: list[EvalItem],
    layer: int,
    replacements: torch.Tensor,
) -> torch.Tensor:
    device = get_model_input_device(model)
    max_len = max(len(item.input_ids) for item in batch)
    input_ids = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
    for row, item in enumerate(batch):
        ids = torch.tensor(item.input_ids, dtype=torch.long, device=device)
        input_ids[row, : len(item.input_ids)] = ids
        attention_mask[row, : len(item.input_ids)] = 1

    module = _module_for_hidden_state_index(model, layer)
    site_positions = torch.tensor([item.site_token_idx for item in batch], dtype=torch.long)

    def hook_fn(_module, _inputs, output):
        if isinstance(output, tuple):
            hidden = output[0].clone()
            rest = output[1:]
            replacement = _replace_vectors(hidden, site_positions, replacements)
            return (replacement,) + rest
        hidden = output.clone()
        return _replace_vectors(hidden, site_positions, replacements)

    handle = module.register_forward_hook(hook_fn)
    try:
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        handle.remove()

    batch_idx = torch.arange(len(batch), device=outputs.logits.device)
    logit_positions = torch.tensor([item.logit_token_idx for item in batch], dtype=torch.long, device=outputs.logits.device)
    candidate_ids = torch.tensor([item.candidate_token_ids for item in batch], dtype=torch.long, device=outputs.logits.device)
    logits_at_position = outputs.logits[batch_idx, logit_positions, :]
    candidate_logits = logits_at_position.gather(dim=1, index=candidate_ids)
    return candidate_logits.detach().float().cpu()


def _replace_vectors(hidden: torch.Tensor, site_positions: torch.Tensor, replacements: torch.Tensor) -> torch.Tensor:
    positions = site_positions.to(hidden.device)
    replacement = replacements.to(device=hidden.device, dtype=hidden.dtype)
    batch_idx = torch.arange(hidden.shape[0], device=hidden.device)
    hidden[batch_idx, positions, :] = replacement
    return hidden


def _margin_for_label(candidate_logits: torch.Tensor, label: str) -> float:
    label_idx = LABELS.index(label)
    answer = candidate_logits[label_idx]
    mask = torch.ones(len(LABELS), dtype=torch.bool)
    mask[label_idx] = False
    other = candidate_logits[mask].max()
    return float(answer - other)


def summarize_patching_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int, str, str, str], list[dict[str, Any]]] = {}
    for record in records:
        key = (
            record["site"],
            int(record["layer"]),
            record["position"],
            record["patch_mode"],
            record["pair_type"],
        )
        groups.setdefault(key, []).append(record)

    rows: list[dict[str, Any]] = []
    for (site, layer, position, patch_mode, pair_type), group in sorted(groups.items()):
        delta_source = np.array([row["delta_source_margin"] for row in group], dtype=float)
        delta_target = np.array([row["delta_target_margin"] for row in group], dtype=float)
        rows.append(
            {
                "site": site,
                "layer": layer,
                "position": position,
                "patch_mode": patch_mode,
                "pair_type": pair_type,
                "n": int(len(group)),
                "mean_delta_source_margin": float(delta_source.mean()),
                "std_delta_source_margin": float(delta_source.std(ddof=1)) if len(delta_source) > 1 else 0.0,
                "sem_delta_source_margin": float(delta_source.std(ddof=1) / math.sqrt(len(delta_source))) if len(delta_source) > 1 else 0.0,
                "median_delta_source_margin": float(np.median(delta_source)),
                "frac_source_margin_positive": float(np.mean(delta_source > 0)),
                "mean_delta_target_margin": float(delta_target.mean()),
                "std_delta_target_margin": float(delta_target.std(ddof=1)) if len(delta_target) > 1 else 0.0,
                "sem_delta_target_margin": float(delta_target.std(ddof=1) / math.sqrt(len(delta_target))) if len(delta_target) > 1 else 0.0,
                "frac_target_margin_negative": float(np.mean(delta_target < 0)),
                "frac_flipped_to_source": float(np.mean([row["flipped_to_source"] for row in group])),
                "frac_flipped_off_target": float(np.mean([row["flipped_off_target"] for row in group])),
            }
        )
    return rows


def write_patching_outputs(
    output_dir: str | Path,
    records: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> None:
    output_dir = Path(output_dir)
    records_path = output_dir / "activation_patching_records.jsonl"
    summary_csv_path = output_dir / "activation_patching_summary.csv"
    summary_json_path = output_dir / "activation_patching_summary.json"
    metadata_path = output_dir / "activation_patching_metadata.json"
    write_jsonl(records_path, records)
    write_json(summary_json_path, summary_rows)
    write_json(metadata_path, metadata)
    ensure_parent_dir(summary_csv_path)
    fieldnames = [
        "site",
        "layer",
        "position",
        "patch_mode",
        "pair_type",
        "n",
        "mean_delta_source_margin",
        "std_delta_source_margin",
        "sem_delta_source_margin",
        "median_delta_source_margin",
        "frac_source_margin_positive",
        "mean_delta_target_margin",
        "std_delta_target_margin",
        "sem_delta_target_margin",
        "frac_target_margin_negative",
        "frac_flipped_to_source",
        "frac_flipped_off_target",
    ]
    with summary_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({key: row.get(key) for key in fieldnames})
