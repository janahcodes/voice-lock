"""Figures for the report and slides (written as PNG files)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")  # no window needed; just write image files
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eval import metrics  # noqa: E402
from eval.trials import TRIAL_TYPES  # noqa: E402

# Colour-blind-safe series colours, plus neutral inks for all text.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

WHO = {  # who is behind each kind of attempt -> (legend label, colour)
    "genuine_correct": ("Owner", BLUE), "genuine_wrong": ("Owner", BLUE),
    "genuine_challenge": ("Owner", BLUE),
    "impostor_correct": ("Impostor", ORANGE), "impostor_wrong": ("Impostor", ORANGE),
    "replay": ("Recording of owner", AQUA),
}


def _style(ax, grid_axis: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=10)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def _finish(fig, ax, title: str, path: Path) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=13, fontweight="bold", pad=14)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def _threshold_line(ax, value: float, vertical: bool = True) -> None:
    """Dashed reference line labelled with its name and number."""
    if vertical:
        ax.axvline(value, color=MUTED, linewidth=1.5, dashes=(6, 4), zorder=2)
        ax.annotate(f"threshold {value:.2f}", xy=(value, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(4, -2), textcoords="offset points", color=MUTED, fontsize=10, va="top")


# ---------------------------------------------------------------- figure 1
def scores_by_type(df: pd.DataFrame, s_thr: float, path: Path) -> None:
    """Every clip's voice-match score, one row per kind of attempt."""
    types = [t for t in TRIAL_TYPES if (df["type"] == t).any()]
    fig, ax = plt.subplots(figsize=(8, 1.2 + 0.75 * len(types)))
    rng = np.random.default_rng(0)
    seen = set()
    crowded = len(df) > 300          # many clips: smaller, lighter dots
    for row, trial_type in enumerate(types):
        scores = df[df["type"] == trial_type]["speaker_score"].to_numpy()
        label, colour = WHO[trial_type]
        jitter = rng.uniform(-0.22, 0.22, len(scores))
        ax.scatter(scores, row + jitter, s=26 if crowded else 64, color=colour, edgecolor="white",
                   linewidth=0.6 if crowded else 1.5, alpha=0.6 if crowded else 0.9, zorder=3,
                   label=None if label in seen else label)
        seen.add(label)
    ax.set_yticks(range(len(types)))
    ax.set_yticklabels([TRIAL_TYPES[t][0] + "\n(should " + TRIAL_TYPES[t][1] + ")" for t in types])
    ax.invert_yaxis()
    ax.set_xlabel("Voice-match score (cosine similarity to the owner's voiceprint)")
    lo = min(-0.1, float(df["speaker_score"].min()) - 0.05)
    ax.set_xlim(lo, 1.02)
    _style(ax, grid_axis="x")
    _threshold_line(ax, s_thr)
    if len(seen) > 1:
        legend = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
                           fontsize=10, labelcolor=INK, handletextpad=0.3)
        for handle in legend.legend_handles:      # keep legend dots solid and full size
            handle.set_sizes([64])
            handle.set_alpha(1.0)
    ax.set_title("Voice factor: score of every test recording", loc="left", color=INK,
                 fontsize=13, fontweight="bold", pad=30)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
def far_frr_threshold(genuine: np.ndarray, impostor: np.ndarray, s_thr: float, path: Path) -> None:
    """FAR and FRR as the threshold moves; they cross at the EER."""
    curve = metrics.sweep(genuine, impostor)
    rate, at = metrics.eer(genuine, impostor)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = curve["threshold"]
    ax.step(x, 100 * curve["frr"], where="mid", color=BLUE, linewidth=2, zorder=3, label="FRR: owner rejected")
    ax.step(x, 100 * curve["far"], where="mid", color=ORANGE, linewidth=2, zorder=3, label="FAR: impostor accepted")
    ax.scatter([at], [100 * rate], s=70, color=INK, edgecolor="white", linewidth=1.5, zorder=4)
    ax.annotate(f"EER {100 * rate:.1f}% at threshold {at:.2f}", xy=(at, 100 * rate), xytext=(0, 60),
                textcoords="offset points", color=INK, fontsize=10, ha="center",
                arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 1})
    ax.set_xlabel("Decision threshold on the voice-match score")
    ax.set_ylabel("Error rate (%)")
    ax.set_ylim(-3, 103)
    _style(ax)
    _threshold_line(ax, s_thr)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
              fontsize=10, labelcolor=INK)
    ax.set_title("Voice factor: error rates against the threshold", loc="left", color=INK,
                 fontsize=13, fontweight="bold", pad=30)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- figure 3
def roc(genuine: np.ndarray, impostor: np.ndarray, path: Path) -> None:
    curve = metrics.sweep(genuine, impostor)
    rate, _ = metrics.eer(genuine, impostor)
    far, tar = 100 * curve["far"], 100 * (1 - curve["frr"])
    order = np.lexsort((tar, far))          # left to right, then bottom to top
    far, tar = far[order], tar[order]
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 100], [0, 100], color=GRID, linewidth=1)
    ax.plot(far, tar, color=BLUE, linewidth=2, zorder=3)
    ax.scatter([100 * rate], [100 * (1 - rate)], s=70, color=INK, edgecolor="white", linewidth=1.5, zorder=4)
    ax.annotate(f"EER {100 * rate:.1f}%", xy=(100 * rate, 100 * (1 - rate)), xytext=(12, -16),
                textcoords="offset points", color=INK, fontsize=10)
    ax.set_xlabel("False accept rate (%): impostors let in")
    ax.set_ylabel("True accept rate (%): owner let in")
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)
    _style(ax, grid_axis="both")
    _finish(fig, ax, "Voice factor: ROC curve", path)


# ---------------------------------------------------------------- figure 4
def unlock_rates(result: Dict, path: Path) -> None:
    """Share of attempts that unlocked, for each factor alone and for the lock."""
    table = result["unlock_table"]
    systems = [("voice_only", "Voice only", BLUE), ("phrase_only", "Passphrase only", ORANGE),
               ("both", "Both (the lock)", AQUA)]
    fig, ax = plt.subplots(figsize=(max(7.5, 1.9 * len(table) + 1.5), 4.6))
    width = 0.24
    for j, (key, label, colour) in enumerate(systems):
        values = [100.0 * r[key] / r["n"] for r in table]
        xs = np.arange(len(table)) + (j - 1) * width
        ax.bar(xs, values, width=width, color=colour, edgecolor="white", linewidth=2, label=label, zorder=3)
        if key == "both":   # label only the headline series; the axis carries the rest
            for x, v in zip(xs, values):
                ax.annotate(f"{v:.0f}%", xy=(x, v), xytext=(0, 4), textcoords="offset points",
                            ha="center", color=INK, fontsize=10, fontweight="bold")
    ax.set_xticks(np.arange(len(table)))
    names = [r["label"].replace(", ", ",\n") + "\n(should " + r["should"] + ")" for r in table]
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Attempts that unlocked (%)")
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    _style(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=10, labelcolor=INK)
    ax.set_title("One factor is not enough: unlock rate by kind of attempt", loc="left",
                 color=INK, fontsize=13, fontweight="bold", pad=30)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def make_all(df: pd.DataFrame, result: Dict, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    s_thr = result["speaker_threshold"]
    scores_by_type(df, s_thr, out_dir / "scores_by_type.png")
    unlock_rates(result, out_dir / "unlock_rates.png")
    usable = df[df["issue"] == ""]
    genuine = usable[usable["type"] == "genuine_correct"]["speaker_score"].to_numpy()
    impostor = usable[usable["type"] == "impostor_correct"]["speaker_score"].to_numpy()
    if len(genuine) and len(impostor):
        far_frr_threshold(genuine, impostor, s_thr, out_dir / "far_frr_threshold.png")
        roc(genuine, impostor, out_dir / "roc.png")
