
from __future__ import annotations

import json
import math

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score



def _fmt(value: float) -> str:
    """Format a ``[0, 1]`` metric value as a percentage string."""
    return f"{value * 100:.2f}%"


def _nanmean(values: list[float]) -> float:
    """Return the mean of *values*, ignoring NaN entries."""
    valid = [v for v in values if not math.isnan(v)]
    return float(np.mean(valid)) if valid else float("nan")


def evaluate_fold(
    probe,
    X: np.ndarray,
    y: np.ndarray,
    idx_train: np.ndarray,
    idx_val: np.ndarray | None,
    idx_test: np.ndarray,
) -> dict:

    probe.fit(X[idx_train], y[idx_train])
    if idx_val is not None and hasattr(probe, "fit_hyperparameters"):
        probe.fit_hyperparameters(X[idx_val], y[idx_val])

    results: dict = {}

    for split_name, idx_split in [
        ("train", idx_train),
        ("val", idx_val),
        ("test", idx_test),
    ]:
        if idx_split is None:
            continue
        y_true = y[idx_split]
        y_pred = probe.predict(X[idx_split])
        y_prob = probe.predict_proba(X[idx_split])[:, 1]

        results[f"{split_name}_accuracy"] = accuracy_score(y_true, y_pred)
        results[f"{split_name}_f1"] = f1_score(y_true, y_pred, zero_division=0)
        try:
            results[f"{split_name}_auroc"] = roc_auc_score(y_true, y_prob)
        except ValueError:
            results[f"{split_name}_auroc"] = float("nan")

    return results



def run_evaluation(
    splits: list[tuple[np.ndarray, np.ndarray | None, np.ndarray]],
    X: np.ndarray,
    y: np.ndarray,
    ProbeClass,
) -> list[dict]:
    fold_results: list[dict] = []

    for fold_idx, (idx_train, idx_val, idx_test) in enumerate(splits):
        fold_label = f"Fold {fold_idx + 1}/{len(splits)}"
        print(f"\n{'─' * 50}")
        print(
            f"  {fold_label}  —  "
            f"train={len(idx_train)}  "
            f"val={len(idx_val) if idx_val is not None else 'N/A'}  "
            f"test={len(idx_test)}"
        )
        print(f"{'─' * 50}")

        dummy = DummyClassifier(strategy="most_frequent")
        dummy.fit(X[idx_train], y[idx_train])
        y_dummy = dummy.predict(X[idx_test])
        baseline_acc = accuracy_score(y[idx_test], y_dummy)
        baseline_f1 = f1_score(y[idx_test], y_dummy, zero_division=0)
        print(f"  Baseline  — Acc: {_fmt(baseline_acc)}  F1: {_fmt(baseline_f1)}")

        probe = ProbeClass()
        metrics = evaluate_fold(probe, X, y, idx_train, idx_val, idx_test)

        print(
            f"  Probe train — Acc: {_fmt(metrics['train_accuracy'])}  "
            f"F1: {_fmt(metrics['train_f1'])}  "
            f"AUROC: {_fmt(metrics['train_auroc'])}"
        )
        if "val_auroc" in metrics:
            print(
                f"  Probe val  — Acc: {_fmt(metrics['val_accuracy'])}  "
                f"F1: {_fmt(metrics['val_f1'])}  "
                f"AUROC: {_fmt(metrics['val_auroc'])}"
            )
        print(
            f"  Probe test — Acc: {_fmt(metrics['test_accuracy'])}  "
            f"F1: {_fmt(metrics['test_f1'])}  "
            f"AUROC: {_fmt(metrics['test_auroc'])}"
        )

        fold_results.append(
            {
                "fold": fold_idx + 1,
                "n_train": len(idx_train),
                "n_val": len(idx_val) if idx_val is not None else 0,
                "n_test": len(idx_test),
                "baseline_accuracy": baseline_acc,
                "baseline_f1": baseline_f1,
                **metrics,
            }
        )

    return fold_results


def print_summary(
    fold_results: list[dict],
    feature_dim: int,
    n_samples: int,
    extract_time: float,
) -> None:
    avg_baseline_acc = _nanmean([r["baseline_accuracy"] for r in fold_results])
    avg_baseline_f1 = _nanmean([r["baseline_f1"] for r in fold_results])
    avg_train_acc = _nanmean([r["train_accuracy"] for r in fold_results])
    avg_train_f1 = _nanmean([r["train_f1"] for r in fold_results])
    avg_train_auroc = _nanmean([r["train_auroc"] for r in fold_results])
    avg_test_acc = _nanmean([r["test_accuracy"] for r in fold_results])
    avg_test_f1 = _nanmean([r["test_f1"] for r in fold_results])
    avg_test_auroc = _nanmean([r["test_auroc"] for r in fold_results])
    avg_val_auroc = _nanmean(
        [r.get("val_auroc", float("nan")) for r in fold_results]
    )

    W = 60
    print("\n" + "=" * W)
    print(" Hallucination Detection — Evaluation Summary")
    if len(fold_results) > 1:
        print(f" (averaged over {len(fold_results)} folds)")
    print("=" * W)
    print(f"  {'Checkpoint':<35} {'Accuracy':>9} {'F1':>7} {'AUROC':>7}")
    print("-" * W)
    print(
        f"  {'1. Majority-class baseline':<35} "
        f"{_fmt(avg_baseline_acc):>9} {_fmt(avg_baseline_f1):>7} {'N/A':>7}"
    )
    print(
        f"  {'2. Probe (train split)':<35} "
        f"{_fmt(avg_train_acc):>9} {_fmt(avg_train_f1):>7} {_fmt(avg_train_auroc):>7}"
    )
    if not math.isnan(avg_val_auroc):
        avg_val_acc = _nanmean(
            [r.get("val_accuracy", float("nan")) for r in fold_results]
        )
        avg_val_f1 = _nanmean(
            [r.get("val_f1", float("nan")) for r in fold_results]
        )
        print(
            f"  {'3. Probe (val split)':<35} "
            f"{_fmt(avg_val_acc):>9} {_fmt(avg_val_f1):>7} {_fmt(avg_val_auroc):>7}"
        )
    print(
        f"  {'4. Probe (test split)':<35} "
        f"{_fmt(avg_test_acc):>9} {_fmt(avg_test_f1):>7} {_fmt(avg_test_auroc):>7}"
    )
    print("-" * W)
    print(f"  Feature dim  : {feature_dim}")
    print(f"  Total samples: {n_samples}")
    print(f"  Folds        : {len(fold_results)}")
    print(f"  Extract time : {extract_time:.1f} s")
    print("=" * W)
    print()
    print(f"★  Primary metric — Test AUROC: {_fmt(avg_test_auroc)}")


def save_predictions(
    probe,
    X_test: np.ndarray,
    ids: list,
    output_file: str = "predictions.csv",
) -> None:
    import pandas as pd

    y_pred = probe.predict(X_test)
    pd.DataFrame({"id": ids, "label": y_pred}).to_csv(output_file, index=False)
    print(f"Predictions saved to '{output_file}'  ({len(y_pred)} samples)")


def save_results(
    fold_results: list[dict],
    feature_dim: int,
    n_samples: int,
    extract_time: float,
    output_file: str = "results.json",
) -> None:
    summary = {
        "folds": fold_results,
        "avg_baseline_accuracy": _nanmean(
            [r["baseline_accuracy"] for r in fold_results]
        ),
        "avg_baseline_f1": _nanmean([r["baseline_f1"] for r in fold_results]),
        "avg_train_accuracy": _nanmean([r["train_accuracy"] for r in fold_results]),
        "avg_train_f1": _nanmean([r["train_f1"] for r in fold_results]),
        "avg_train_auroc": _nanmean([r["train_auroc"] for r in fold_results]),
        "avg_val_auroc": _nanmean(
            [r.get("val_auroc", float("nan")) for r in fold_results]
        ),
        "avg_test_accuracy": _nanmean([r["test_accuracy"] for r in fold_results]),
        "avg_test_f1": _nanmean([r["test_f1"] for r in fold_results]),
        "avg_test_auroc": _nanmean([r["test_auroc"] for r in fold_results]),
        "feature_dim": feature_dim,
        "n_samples": n_samples,
        "n_folds": len(fold_results),
        "extract_time_s": extract_time,
    }

    with open(output_file, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nResults saved to '{output_file}'")
