"""Build the results figure from the evaluation JSON files and the training logs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CONDITIONS = [
    ("clean", "Clean"),
    ("noisy", "Noise 10 dB"),
    ("overlap_noisy", "Overlap + noise"),
]

SYSTEM_STYLE = {
    "zero_shot": {"label": "Whisper tiny, zero-shot", "colour": "#9aa5b1"},
    "finetuned_clean": {"label": "Fine-tuned, clean audio", "colour": "#2f6f9f"},
    "finetuned_augmented": {"label": "Fine-tuned + augmentation", "colour": "#c2571f"},
}


def load_metrics(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_learning_curve(log_path: Path) -> tuple[list[int], list[float]]:
    steps, wers = [], []
    with log_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("dev_wer"):
                steps.append(int(row["step"]))
                wers.append(float(row["dev_wer"]) * 100)
    return steps, wers


def plot(
    results_dir: Path,
    output_path: Path,
    systems: list[str],
    curves: dict[str, Path],
    title: str = "Egyptian dialect ASR on MGB-3 held-out programmes",
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), gridspec_kw={"width_ratios": [1.15, 1.15, 1.0]})
    fig.patch.set_facecolor("white")

    for ax, metric, metric_label in (
        (axes[0], "wer", "Word error rate (%)"),
        (axes[1], "cer", "Character error rate (%)"),
    ):
        n_systems = len(systems)
        width = 0.8 / max(1, n_systems)
        positions = range(len(CONDITIONS))
        for i, tag in enumerate(systems):
            style = SYSTEM_STYLE.get(tag, {"label": tag, "colour": None})
            metrics = load_metrics(results_dir / f"metrics_{tag}.json")
            values = [metrics["conditions"][cond][metric] * 100 for cond, _ in CONDITIONS]
            offsets = [p - 0.4 + width * (i + 0.5) for p in positions]
            bars = ax.bar(offsets, values, width=width * 0.92, label=style["label"], color=style["colour"])
            for bar, value in zip(bars, values):
                ax.annotate(
                    f"{value:.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2, value),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color="#1f2933",
                )
        ax.set_xticks(list(positions))
        ax.set_xticklabels([label for _, label in CONDITIONS], fontsize=9.5)
        ax.set_ylabel(metric_label, fontsize=10)
        ax.set_ylim(0, 1.23 * max(p.get_height() for p in ax.patches))
        ax.yaxis.grid(True, color="#e3e8ee", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color("#c6ccd4")
        ax.spines["bottom"].set_color("#c6ccd4")

    axes[0].legend(frameon=False, fontsize=8.6, loc="upper left")

    for tag, log_path in curves.items():
        style = SYSTEM_STYLE.get(tag, {"label": tag, "colour": None})
        steps, wers = load_learning_curve(log_path)
        if steps:
            axes[2].plot(steps, wers, marker="o", markersize=4, linewidth=1.8, label=style["label"], color=style["colour"])
    axes[2].set_xlabel("Fine-tuning step", fontsize=10)
    axes[2].set_ylabel("Dev WER (%)", fontsize=10)
    axes[2].set_title("Learning curve (16-clip dev slice for this run)", fontsize=9.5, color="#3e4c59")
    axes[2].yaxis.grid(True, color="#e3e8ee", linewidth=0.8)
    axes[2].set_axisbelow(True)
    for side in ("top", "right"):
        axes[2].spines[side].set_visible(False)
    axes[2].spines["left"].set_color("#c6ccd4")
    axes[2].spines["bottom"].set_color("#c6ccd4")
    axes[2].legend(frameon=False, fontsize=8.4, loc="upper right")

    fig.suptitle(title, fontsize=12.5, color="#1f2933", x=0.012, ha="left")
    fig.text(
        0.012,
        0.005,
        "MGB-3 Egyptian Arabic held-out test slice (12 clips). Noise 10 dB SNR pink noise; overlap mixes a second programme's talker at 5 dB SNR plus 15 dB noise.",
        fontsize=7.8,
        color="#616e7c",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.94))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170)
    plt.close(fig)
    return output_path
