from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np


def save_ranking_plot(candidates: Sequence[str], potentials: Sequence[float], path: str | Path) -> None:
    order = np.argsort(potentials)
    labels = [candidates[index] for index in order]
    values = np.asarray(potentials)[order]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(labels, values)
    ax.set_xlabel("Latent grammaticalization potential")
    ax.set_title("GRAIL-LLM reference ranking")
    fig.tight_layout()
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_curriculum_heatmap(
    candidates: Sequence[str],
    priority: np.ndarray,
    path: str | Path,
    level_labels: Sequence[str] | None = None,
) -> None:
    matrix = np.asarray(priority, dtype=float)
    level_labels = level_labels or [f"Level {i + 1}" for i in range(matrix.shape[1])]
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(matrix, aspect="auto")
    ax.set_yticks(np.arange(len(candidates)), labels=candidates)
    ax.set_xticks(np.arange(len(level_labels)), labels=level_labels, rotation=30, ha="right")
    ax.set_xlabel("Recommended instructional stage")
    ax.set_title("Curriculum priority")
    fig.colorbar(image, ax=ax, label="Priority")
    fig.tight_layout()
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_metric_bars(table: Mapping[str, Mapping[str, float]], path: str | Path) -> None:
    methods = list(table)
    metrics = list(next(iter(table.values())))
    x = np.arange(len(methods))
    width = 0.8 / len(metrics)
    fig, ax = plt.subplots(figsize=(10, 5))
    for index, metric in enumerate(metrics):
        values = [table[method][metric] for method in methods]
        ax.bar(x + (index - (len(metrics) - 1) / 2) * width, values, width, label=metric)
    ax.set_xticks(x, labels=methods, rotation=20, ha="right")
    ax.legend()
    ax.set_ylabel("Score")
    fig.tight_layout()
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
