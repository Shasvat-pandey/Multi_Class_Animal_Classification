"""Evaluate MCAR.keras on the 10% validation split and generate metrics & charts.

Usage:
    python evaluate.py
    python evaluate.py --dataset-path /path/to/animals/animals
"""

from __future__ import annotations

import argparse
import bz2
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "MCAR.keras"
MODEL_ARCHIVE = ROOT / "MCAR.keras.bz2"
CLASS_NAMES_PATH = ROOT / "class_names.json"
DOCS_DIR = ROOT / "docs"
IMAGES_DIR = DOCS_DIR / "images"


def _patch_legacy_dropout_config(keras_path: Path) -> None:
    """Fix legacy MCAR.keras config where Dropout(0, 5) stored noise_shape=5 (int)."""
    with zipfile.ZipFile(keras_path, "r") as zin:
        cfg_raw = zin.read("config.json").decode("utf-8")
        if '"noise_shape": 5' not in cfg_raw:
            return
        cfg_fixed = cfg_raw.replace('"noise_shape": 5', '"noise_shape": null')
        tmp_path = keras_path.with_suffix(".keras.tmp")
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_STORED) as zout:
            for item in zin.infolist():
                data = cfg_fixed.encode("utf-8") if item.filename == "config.json" else zin.read(item.filename)
                zout.writestr(item, data)
    shutil.move(str(tmp_path), str(keras_path))


def ensure_model() -> Path:
    if not MODEL_PATH.exists():
        if not MODEL_ARCHIVE.exists():
            raise FileNotFoundError(
                f"Neither {MODEL_PATH.name} nor {MODEL_ARCHIVE.name} was found in {ROOT}."
            )
        print(f"Decompressing {MODEL_ARCHIVE.name} -> {MODEL_PATH.name}...")
        with bz2.open(MODEL_ARCHIVE, "rb") as src, open(MODEL_PATH, "wb") as dst:
            shutil.copyfileobj(src, dst)
    _patch_legacy_dropout_config(MODEL_PATH)
    return MODEL_PATH


def resolve_dataset_path(cli_path: str | None) -> Path:
    if cli_path:
        p = Path(cli_path)
        if not p.exists():
            raise FileNotFoundError(f"Provided dataset path does not exist: {p}")
        return p

    import kagglehub

    downloaded = Path(
        kagglehub.dataset_download(
            "iamsouravbanerjee/animal-image-dataset-90-different-animals"
        )
    )
    nested = downloaded / "animals" / "animals"
    if nested.exists():
        return nested
    alt = downloaded / "animals"
    if alt.exists():
        return alt
    return downloaded


def plot_full_confusion_matrix(cm: np.ndarray, class_names: list[str], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(24, 22))
    sns.heatmap(
        cm,
        cmap="Blues",
        square=True,
        cbar_kws={"shrink": 0.7, "label": "Number of images"},
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title("90-Class Confusion Matrix (Validation Set, n=540)", fontsize=20, pad=18)
    ax.set_xlabel("Predicted Class", fontsize=16, labelpad=12)
    ax.set_ylabel("True Class", fontsize=16, labelpad=12)
    ax.tick_params(axis="x", labelsize=7, rotation=90)
    ax.tick_params(axis="y", labelsize=7, rotation=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_worst_classes_and_errors(
    cm: np.ndarray,
    class_names: list[str],
    out_path: Path,
    top_k: int = 15,
) -> tuple[list[dict], list[dict]]:
    # Per-class errors (off-diagonal row sums)
    row_sums = cm.sum(axis=1)
    diag = np.diag(cm)
    errors = row_sums - diag
    recalls = np.divide(diag, row_sums, out=np.zeros_like(diag, dtype=float), where=row_sums > 0)

    order = np.argsort(-errors)
    worst_idx = [int(i) for i in order[:top_k] if errors[i] > 0]
    if not worst_idx:
        worst_idx = list(range(min(top_k, len(class_names))))

    # Top specific confusion pairs (true -> predicted)
    pair_counter: Counter[tuple[str, str]] = Counter()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                pair_counter[(class_names[i], class_names[j])] = int(cm[i, j])
    top_pairs = pair_counter.most_common(12)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Left: Per-class validation accuracy for most-error-prone classes
    labels_left = [class_names[i] for i in worst_idx][::-1]
    vals_left = [recalls[i] * 100.0 for i in worst_idx][::-1]
    err_counts = [int(errors[i]) for i in worst_idx][::-1]
    bars = axes[0].barh(labels_left, vals_left, color="#e07a5f", edgecolor="#b24e35")
    axes[0].set_xlim(0, 108)
    axes[0].set_xlabel("Validation Recall (%)", fontsize=11)
    axes[0].set_title(f"Lowest-Recall Classes (Top {len(worst_idx)} by Errors)", fontsize=13, pad=10)
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)
    for bar, err, tot in zip(bars, err_counts, [int(row_sums[i]) for i in worst_idx][::-1]):
        axes[0].text(
            bar.get_width() + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.0f}% ({tot - err}/{tot})",
            va="center",
            fontsize=8.5,
            color="#333333",
        )

    # Right: Most frequent misclassification pairs
    if top_pairs:
        pair_labels = [f"{t} → {p}" for (t, p), _ in top_pairs][::-1]
        pair_counts = [c for _, c in top_pairs][::-1]
        bars2 = axes[1].barh(pair_labels, pair_counts, color="#3d5a80", edgecolor="#233754")
        axes[1].set_xlabel("Misclassified Images (Count)", fontsize=11)
        axes[1].set_title("Most Frequent Misclassification Pairs (True → Pred)", fontsize=13, pad=10)
        axes[1].set_xlim(0, max(pair_counts) + 1.2)
        axes[1].grid(axis="x", linestyle="--", alpha=0.4)
        for bar, cnt in zip(bars2, pair_counts):
            axes[1].text(
                bar.get_width() + 0.1,
                bar.get_y() + bar.get_height() / 2,
                str(cnt),
                va="center",
                fontsize=9,
                fontweight="bold",
                color="#222222",
            )
    else:
        axes[1].text(0.5, 0.5, "No misclassifications", ha="center", va="center")
        axes[1].axis("off")

    fig.suptitle("Error Analysis — MobileNetV2 on 90-Class Animal Validation Set", fontsize=15, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    worst_summary = [
        {
            "class": class_names[i],
            "correct": int(diag[i]),
            "total": int(row_sums[i]),
            "errors": int(errors[i]),
            "recall": round(float(recalls[i]), 4),
        }
        for i in worst_idx
    ]
    pairs_summary = [
        {"true": t, "predicted": p, "count": c} for (t, p), c in top_pairs
    ]
    return worst_summary, pairs_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MCAR.keras on the validation split.")
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help="Path to the 'animals/animals' directory containing the 90 class subfolders.",
    )
    args = parser.parse_args()

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    model_path = ensure_model()
    dataset_path = resolve_dataset_path(args.dataset_path)
    print(f"Using dataset: {dataset_path}")

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        saved_class_names = json.load(f)

    # IMPORTANT: shuffle=False so y_true matches prediction order
    datagen = ImageDataGenerator(rescale=1.0 / 255.0, validation_split=0.1)
    val_gen = datagen.flow_from_directory(
        str(dataset_path),
        target_size=(224, 224),
        batch_size=64,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
    )

    gen_class_names = [k for k, _ in sorted(val_gen.class_indices.items(), key=lambda kv: kv[1])]
    if gen_class_names != saved_class_names:
        raise ValueError("Generator class ordering does not match class_names.json!")

    print(f"Loading model from {model_path.name}...")
    model = load_model(str(model_path), compile=True)

    print("Running evaluation on validation set...")
    val_loss, val_acc_keras = model.evaluate(val_gen, verbose=1)
    val_gen.reset()
    probs = model.predict(val_gen, verbose=1)

    y_true = val_gen.classes
    y_pred = np.argmax(probs, axis=1)

    # Top-5 accuracy
    top5_indices = np.argsort(probs, axis=1)[:, -5:]
    top5_hits = sum(int(y_true[i] in top5_indices[i]) for i in range(len(y_true)))
    top5_acc = top5_hits / len(y_true)

    acc = accuracy_score(y_true, y_pred)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    report_text = classification_report(
        y_true,
        y_pred,
        target_names=gen_class_names,
        digits=4,
        zero_division=0,
    )
    report_path = DOCS_DIR / "classification_report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"Saved classification report -> {report_path}")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(gen_class_names))))
    cm_path = IMAGES_DIR / "confusion_matrix.png"
    plot_full_confusion_matrix(cm, gen_class_names, cm_path)
    print(f"Saved full confusion matrix -> {cm_path}")

    worst_path = IMAGES_DIR / "confusion_matrix_worst_classes.png"
    worst_classes, top_pairs = plot_worst_classes_and_errors(cm, gen_class_names, worst_path)
    print(f"Saved error analysis chart -> {worst_path}")

    # Perfect classes count
    per_class_diag = np.diag(cm)
    per_class_total = cm.sum(axis=1)
    perfect_classes = [
        gen_class_names[i]
        for i in range(len(gen_class_names))
        if per_class_total[i] > 0 and per_class_diag[i] == per_class_total[i]
    ]

    summary = {
        "num_classes": len(gen_class_names),
        "validation_samples": int(len(y_true)),
        "correct_predictions": int((y_true == y_pred).sum()),
        "incorrect_predictions": int((y_true != y_pred).sum()),
        "validation_loss": round(float(val_loss), 4),
        "validation_accuracy": round(float(acc), 4),
        "validation_accuracy_keras": round(float(val_acc_keras), 4),
        "top5_accuracy": round(float(top5_acc), 4),
        "top5_correct": int(top5_hits),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "perfect_classes_count": len(perfect_classes),
        "perfect_classes": perfect_classes,
        "worst_classes": worst_classes,
        "top_confusion_pairs": top_pairs,
    }
    summary_path = DOCS_DIR / "metrics_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved metrics summary -> {summary_path}")

    print("\n=== EVALUATION SUMMARY ===")
    print(f"Samples:          {summary['validation_samples']}")
    print(f"Correct:          {summary['correct_predictions']} / {summary['validation_samples']}")
    print(f"Top-1 Accuracy:   {summary['validation_accuracy'] * 100:.2f}%")
    print(f"Top-5 Accuracy:   {summary['top5_accuracy'] * 100:.2f}%")
    print(f"Validation Loss:  {summary['validation_loss']:.4f}")
    print(f"Macro F1:         {summary['macro_f1']:.4f}")
    print(f"Perfect classes:  {summary['perfect_classes_count']} / {summary['num_classes']}")


if __name__ == "__main__":
    main()
