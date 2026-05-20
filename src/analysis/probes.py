from __future__ import annotations

import logging
import csv
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.utils.io import ensure_parent_dir, write_json

logger = logging.getLogger(__name__)


def _load_activation_payloads(activation_dir: str | Path) -> list[dict[str, Any]]:
    paths = sorted(Path(activation_dir).glob("*.pt"))
    payloads: list[dict[str, Any]] = []
    for path in paths:
        payload = torch.load(path, map_location="cpu")
        payload["_path"] = str(path)
        payloads.append(payload)
    return payloads


def _label_counts(labels: list[str]) -> dict[str, int]:
    return dict(Counter(labels))


def _collect_matrix(
    payloads: list[dict[str, Any]],
    target: str,
    position: str,
    layer: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    xs: list[np.ndarray] = []
    ys: list[str] = []
    skipped_missing_position = 0
    skipped_missing_label = 0
    skipped_missing_layer = 0

    for payload in payloads:
        label = payload.get(target)
        if label not in {"A", "B", "C", "D"}:
            skipped_missing_label += 1
            continue
        hidden_by_position = payload.get("hidden_states", {})
        if position not in hidden_by_position:
            skipped_missing_position += 1
            continue
        selected_layers = list(payload["selected_layers"])
        selected_layer = max(selected_layers) if layer is None else int(layer)
        if selected_layer not in selected_layers:
            skipped_missing_layer += 1
            continue
        layer_row = selected_layers.index(selected_layer)
        vector = hidden_by_position[position][layer_row].numpy()
        xs.append(vector)
        ys.append(label)

    meta = {
        "target": target,
        "position": position,
        "layer": max(payloads[0]["selected_layers"]) if payloads and layer is None else layer,
        "num_payloads": len(payloads),
        "num_examples": len(xs),
        "skipped_missing_label": skipped_missing_label,
        "skipped_missing_position": skipped_missing_position,
        "skipped_missing_layer": skipped_missing_layer,
        "label_distribution": _label_counts(ys),
    }
    if not xs:
        return np.empty((0, 0), dtype=np.float32), np.array([], dtype=str), meta
    return np.stack(xs).astype(np.float32), np.array(ys), meta


def _should_fallback(meta: dict[str, Any]) -> bool:
    counts = meta["label_distribution"]
    return meta["num_examples"] < 4 or len(counts) < 2


def _majority_baseline(y_train: np.ndarray, y_test: np.ndarray) -> float:
    majority_label = Counter(y_train.tolist()).most_common(1)[0][0]
    return float(np.mean(y_test == majority_label))


def _fit_logistic_probe(x_train: np.ndarray, y_train: np.ndarray, seed: int):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier

    base_clf = LogisticRegression(
        max_iter=500,
        random_state=seed,
        solver="liblinear",
        dual=x_train.shape[0] < x_train.shape[1],
    )
    clf = OneVsRestClassifier(base_clf)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(x_train, y_train)
    return clf


def _train_with_sklearn(
    x: np.ndarray,
    y: np.ndarray,
    test_size: float,
    seed: int,
) -> dict[str, Any]:
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split

    counts = Counter(y.tolist())
    n_classes = len(counts)
    test_count = max(1, int(round(len(y) * test_size)))
    stratify = y if min(counts.values()) >= 2 and test_count >= n_classes else None

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=stratify,
    )
    if len(set(y_train.tolist())) < 2:
        raise ValueError("Training split has fewer than two classes; collect more examples.")

    clf = _fit_logistic_probe(x_train, y_train, seed)
    pred = clf.predict(x_test)

    return {
        "backend": "sklearn_logistic_regression",
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "majority_baseline": _majority_baseline(y_train, y_test),
        "train_label_distribution": _label_counts(y_train.tolist()),
        "test_label_distribution": _label_counts(y_test.tolist()),
    }


def _train_eval_with_fixed_split(
    x: np.ndarray,
    y: np.ndarray,
    test_size: float,
    seed: int,
    shuffled_labels: bool = False,
) -> dict[str, Any]:
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split

    indices = np.arange(len(y))
    counts = Counter(y.tolist())
    n_classes = len(counts)
    test_count = max(1, int(round(len(y) * test_size)))
    stratify = y if min(counts.values()) >= 2 and test_count >= n_classes else None

    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
        stratify=stratify,
    )
    y_train = y[train_idx].copy()
    y_test = y[test_idx]
    if shuffled_labels:
        rng = np.random.default_rng(seed)
        y_train = rng.permutation(y_train)

    if len(set(y_train.tolist())) < 2:
        raise ValueError("Training split has fewer than two classes; collect more examples.")

    clf = _fit_logistic_probe(x[train_idx], y_train, seed)
    pred = clf.predict(x[test_idx])
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "majority_baseline": _majority_baseline(y[train_idx], y[test_idx]),
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
        "train_label_distribution": _label_counts(y[train_idx].tolist()),
        "test_label_distribution": _label_counts(y_test.tolist()),
        "backend": "sklearn_logistic_regression",
    }


def _train_with_torch(
    x: np.ndarray,
    y: np.ndarray,
    test_size: float,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    indices = np.arange(len(y))
    rng.shuffle(indices)
    test_count = max(1, int(round(len(y) * test_size)))
    test_idx = indices[:test_count]
    train_idx = indices[test_count:]

    labels = sorted(set(y.tolist()))
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    x_train = torch.tensor(x[train_idx], dtype=torch.float32)
    x_test = torch.tensor(x[test_idx], dtype=torch.float32)
    y_train = torch.tensor([label_to_idx[label] for label in y[train_idx]], dtype=torch.long)
    y_test = torch.tensor([label_to_idx[label] for label in y[test_idx]], dtype=torch.long)

    if len(set(y[train_idx].tolist())) < 2:
        raise ValueError("Training split has fewer than two classes; collect more examples.")

    torch.manual_seed(seed)
    clf = torch.nn.Linear(x.shape[1], len(labels))
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(200):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(clf(x_train), y_train)
        loss.backward()
        opt.step()

    with torch.no_grad():
        pred = clf(x_test).argmax(dim=-1)
        accuracy = float((pred == y_test).float().mean().item())

    return {
        "backend": "torch_linear_classifier",
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "accuracy": accuracy,
        "majority_baseline": _majority_baseline(y[train_idx], y[test_idx]),
        "train_label_distribution": _label_counts(y[train_idx].tolist()),
        "test_label_distribution": _label_counts(y[test_idx].tolist()),
    }


def train_sanity_probe(
    activation_dir: str | Path,
    target: str,
    fallback_target: str,
    test_size: float,
    seed: int,
    output_path: str | Path,
    position: str = "prompt_last",
) -> dict[str, Any]:
    payloads = _load_activation_payloads(activation_dir)
    x, y, meta = _collect_matrix(payloads, target=target, position=position)

    used_target = target
    fallback_used = False
    if _should_fallback(meta) and fallback_target != target:
        logger.warning(
            "Probe target %s has too few usable examples/classes; falling back to %s",
            target,
            fallback_target,
        )
        x, y, meta = _collect_matrix(payloads, target=fallback_target, position=position)
        used_target = fallback_target
        fallback_used = True

    metrics: dict[str, Any] = {
        **meta,
        "used_target": used_target,
        "fallback_used": fallback_used,
        "requested_target": target,
        "fallback_target": fallback_target,
        "seed": seed,
    }

    if _should_fallback(meta):
        metrics["error"] = "Need at least four usable examples and two labels for probe training."
        write_json(output_path, metrics)
        return metrics

    try:
        train_metrics = _train_with_sklearn(x, y, test_size=test_size, seed=seed)
    except ImportError:
        train_metrics = _train_with_torch(x, y, test_size=test_size, seed=seed)

    metrics.update(train_metrics)
    write_json(output_path, metrics)
    return metrics


def train_probe_grid(
    activation_dir: str | Path,
    targets: list[str],
    positions: list[str],
    test_size: float,
    seed: int,
    min_examples: int,
    output_csv: str | Path,
    output_json: str | Path,
    n_repeats: int = 1,
    layers: list[int] | None = None,
) -> list[dict[str, Any]]:
    payloads = _load_activation_payloads(activation_dir)
    if not payloads:
        raise FileNotFoundError(f"No activation .pt files found in {activation_dir}")

    available_layers = sorted({layer for payload in payloads for layer in payload.get("selected_layers", [])})
    if layers is None:
        layers_to_run = available_layers
    else:
        requested_layers = [int(layer) for layer in layers]
        layers_to_run = [layer for layer in requested_layers if layer in available_layers]
        if not layers_to_run:
            raise ValueError(f"None of the requested layers {requested_layers} are available: {available_layers}")
    rows: list[dict[str, Any]] = []

    for target in targets:
        for layer in layers_to_run:
            for position in positions:
                x, y, meta = _collect_matrix(payloads, target=target, position=position, layer=layer)
                row: dict[str, Any] = {
                    "layer": layer,
                    "position": position,
                    "target": target,
                    "num_examples": meta["num_examples"],
                    "label_distribution": meta["label_distribution"],
                    "skipped_missing_label": meta["skipped_missing_label"],
                    "skipped_missing_position": meta["skipped_missing_position"],
                    "skipped_missing_layer": meta["skipped_missing_layer"],
                    "accuracy": None,
                    "accuracy_std": None,
                    "majority_baseline": None,
                    "majority_baseline_std": None,
                    "shuffled_baseline": None,
                    "shuffled_baseline_std": None,
                    "n_repeats": int(n_repeats),
                    "status": "ok",
                }

                if meta["num_examples"] < min_examples or len(meta["label_distribution"]) < 2:
                    row["status"] = "skipped_insufficient_data"
                    rows.append(row)
                    continue

                try:
                    repeat_metrics = []
                    shuffled_metrics = []
                    for repeat_idx in range(int(n_repeats)):
                        repeat_seed = int(seed) + repeat_idx
                        repeat_metrics.append(
                            _train_eval_with_fixed_split(
                                x=x,
                                y=y,
                                test_size=test_size,
                                seed=repeat_seed,
                                shuffled_labels=False,
                            )
                        )
                        shuffled_metrics.append(
                            _train_eval_with_fixed_split(
                                x=x,
                                y=y,
                                test_size=test_size,
                                seed=repeat_seed,
                                shuffled_labels=True,
                            )
                        )
                except Exception as exc:
                    row["status"] = "error"
                    row["error"] = str(exc)
                    rows.append(row)
                    continue

                accuracies = np.array([m["accuracy"] for m in repeat_metrics], dtype=float)
                majorities = np.array([m["majority_baseline"] for m in repeat_metrics], dtype=float)
                shuffled_accuracies = np.array([m["accuracy"] for m in shuffled_metrics], dtype=float)
                trained = repeat_metrics[0]
                row.update(
                    {
                        "accuracy": float(accuracies.mean()),
                        "accuracy_std": float(accuracies.std(ddof=1)) if len(accuracies) > 1 else 0.0,
                        "majority_baseline": float(majorities.mean()),
                        "majority_baseline_std": float(majorities.std(ddof=1)) if len(majorities) > 1 else 0.0,
                        "shuffled_baseline": float(shuffled_accuracies.mean()),
                        "shuffled_baseline_std": (
                            float(shuffled_accuracies.std(ddof=1)) if len(shuffled_accuracies) > 1 else 0.0
                        ),
                        "train_size": trained["train_size"],
                        "test_size": trained["test_size"],
                        "train_label_distribution": trained["train_label_distribution"],
                        "test_label_distribution": trained["test_label_distribution"],
                        "backend": trained["backend"],
                    }
                )
                rows.append(row)

    write_json(output_json, rows)
    _write_probe_grid_csv(output_csv, rows)
    return rows


def _write_probe_grid_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    ensure_parent_dir(path)
    fieldnames = [
        "layer",
        "position",
        "target",
        "num_examples",
        "accuracy",
        "accuracy_std",
        "majority_baseline",
        "majority_baseline_std",
        "shuffled_baseline",
        "shuffled_baseline_std",
        "n_repeats",
        "status",
        "label_distribution",
        "train_size",
        "test_size",
        "backend",
        "skipped_missing_label",
        "skipped_missing_position",
        "skipped_missing_layer",
        "error",
    ]
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})
