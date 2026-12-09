"""Compact diagnostic figures for the post-NAMD audits.

The event panels follow one rule: **no diagnostic text on the axes**.  A panel
carries its event name as a title and nothing else; gaps, characters and
classifications go to the CSV/JSON/TXT outputs the same audit writes.  Every
curve drawn is a quantity also written to a table.

Colours are per fragment.  A marker is coloured by mixing the fragment colours
with that sample's weights, so a 50/50 state is visibly between the two.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from .common import AuditEvent  # noqa: E402
from .series import FragmentSeries  # noqa: E402

FORMATS = ("png", "pdf")

#: Neutral fallback palette, assigned to groups in declaration order.
DEFAULT_PALETTE = [
    (0.20, 0.35, 0.90),
    (0.10, 0.70, 0.30),
    (0.95, 0.55, 0.10),
    (0.60, 0.25, 0.70),
    (0.85, 0.20, 0.25),
    (0.35, 0.35, 0.35),
]


def group_colors(group_names: Sequence[str], colors: Optional[Mapping[str, Sequence[float]]] = None):
    """RGB per group: the caller's mapping where given, else the fallback palette."""
    out: Dict[str, np.ndarray] = {}
    for i, name in enumerate(group_names):
        if colors and name in colors:
            out[name] = np.asarray(colors[name], dtype=float)
        else:
            out[name] = np.asarray(DEFAULT_PALETTE[i % len(DEFAULT_PALETTE)], dtype=float)
    return out


def character_rgb(weights: np.ndarray, group_names: Sequence[str], colors=None) -> np.ndarray:
    """Weight-mixed colour for each sample; ``weights[..., group]`` -> ``[..., 3]``."""
    palette = group_colors(group_names, colors)
    stack = np.stack([palette[name] for name in group_names])  # (ngroup, 3)
    return np.clip(np.asarray(weights) @ stack, 0.0, 1.0)


def _save(figure, stem: Path, dpi: int) -> List[Path]:
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for extension in FORMATS:
        path = stem.with_suffix(f".{extension}")
        figure.savefig(path, dpi=dpi, bbox_inches="tight")
        written.append(path)
    plt.close(figure)
    return written


def plot_event_panel(
    ax,
    series: FragmentSeries,
    event: AuditEvent,
    *,
    bands: Optional[Sequence[int]] = None,
    padding: int = 20,
    context_bands: Optional[Sequence[int]] = None,
    show_context: bool = True,
    band_labels: bool = True,
    dot_size: float = 18.0,
    colors=None,
    title: Optional[str] = None,
) -> None:
    """One event: shaded window, faint context, character-coloured target bands."""
    frame_at = series.frame_index()
    band_at = series.band_index()
    frames = [f for f in event.frames(padding) if f in frame_at]
    if not frames:
        # A state of the input, not a diagnostic: say the panel is empty on purpose.
        ax.set_title(title or event.name, fontsize=11, pad=6)
        ax.text(0.5, 0.5, "no frames loaded", transform=ax.transAxes, ha="center",
                va="center", fontsize=9, color="0.45")
        ax.set_xticks([])
        ax.set_yticks([])
        return
    rows = [frame_at[f] for f in frames]
    target = [b for b in (bands or event.bands or series.bands) if b in band_at]
    context = [b for b in (context_bands if context_bands is not None else series.bands) if b in band_at]
    rgb = character_rgb(series.weights, series.group_names, colors)
    x = np.asarray(frames)

    if show_context:
        for band in context:
            if band in target:
                continue
            ax.plot(x, series.energies[rows, band_at[band]], color="0.83", lw=0.7, alpha=0.7, zorder=1)
    for band in target:
        bi = band_at[band]
        y = series.energies[rows, bi]
        ax.plot(x, y, color="0.22", lw=0.9, alpha=0.75, zorder=2)
        ax.scatter(x, y, c=rgb[rows, bi, :], s=dot_size, edgecolors="none", alpha=0.95, zorder=3)
        if band_labels:
            j = min(3, len(x) - 1)
            ax.text(x[j], y[j], f"{band}", fontsize=8, va="bottom", ha="left", color="0.15", zorder=4)

    ax.axvspan(event.first, event.last, color="0.88", alpha=0.7, zorder=0)
    ax.axvline(event.first, color="0.55", lw=0.6, ls="--", alpha=0.8)
    ax.axvline(event.last, color="0.55", lw=0.6, ls="--", alpha=0.8)
    block = series.energies[np.ix_(rows, [band_at[b] for b in target])]
    ymin, ymax = float(np.nanmin(block)), float(np.nanmax(block))
    span = max(ymax - ymin, 0.04)
    ax.set_ylim(ymin - 0.08 * span, ymax + 0.08 * span)
    ax.set_xlim(frames[0], frames[-1])
    ax.set_title(title or event.name, fontsize=11, pad=6)
    ax.set_xlabel("MD frame")
    ax.set_ylabel("KS energy [eV]")
    ax.grid(ls="--", lw=0.35, alpha=0.30)


def plot_crossing_panels(
    series: FragmentSeries,
    events: Sequence[AuditEvent],
    stem,
    *,
    padding: int = 20,
    ncols: int = 2,
    context_bands: Optional[Sequence[int]] = None,
    show_context: bool = True,
    band_labels: bool = True,
    dot_size: float = 18.0,
    colors=None,
    legend_labels: Optional[Mapping[str, str]] = None,
    suptitle: Optional[str] = None,
    panel_size=(5.25, 3.7),
    dpi: int = 500,
) -> List[Path]:
    """All events as compact panels in one figure; writes ``stem.png`` and ``stem.pdf``.

    Each event is its own panel.  The panels share a legend, never an axis: a
    shared axis would invite reading the windows as one series.
    """
    n = len(events)
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
        constrained_layout=True, squeeze=False,
    )
    flat = axes.ravel()
    for ax, event in zip(flat, events):
        plot_event_panel(
            ax, series, event, padding=padding, context_bands=context_bands,
            show_context=show_context, band_labels=band_labels, dot_size=dot_size, colors=colors,
        )
    for ax in flat[n:]:
        ax.set_visible(False)
    palette = group_colors(series.group_names, colors)
    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=palette[g],
               markeredgecolor="none", markersize=6.5,
               label=(legend_labels or {}).get(g, f"{g} character"))
        for g in series.group_names
    ]
    if show_context:
        handles.append(Line2D([0], [0], color="0.83", lw=1.0, label="other bands"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 1.0), fontsize=9)
    if suptitle:
        fig.suptitle(suptitle, fontsize=13, y=1.075)
    return _save(fig, Path(stem), dpi)


def plot_fragment_shift_overview(series: FragmentSeries, result, stem, *, group: str,
                                 reference_group: Optional[str] = None, dpi: int = 400) -> List[Path]:
    """Four panels for one fragment: raw energies, alignment, internal spread, one-frame changes."""
    key = group.lower()
    frames = np.asarray([row["frame"] for row in result.frame_rows])

    def column(name):
        return np.asarray([np.nan if row.get(name) is None else row[name] for row in result.frame_rows],
                          dtype=float)

    fig, axes = plt.subplots(4, 1, figsize=(11.5, 10.5), sharex=True, constrained_layout=True)
    ax = axes[0]
    for bi, band in enumerate(series.bands):
        ax.plot(series.frames, series.energies[:, bi], lw=0.8, label=f"band {band}")
    ax.set_ylabel("KS energy [eV]")
    ax.set_title("Selected KS eigenvalues")
    ax.legend(ncol=3, fontsize=7, frameon=False)

    ax = axes[1]
    if reference_group:
        ref = reference_group.lower()
        for g in result.groups:
            name = f"{g.lower()}_minus_{ref}_centroid"
            if name in result.frame_header():
                ax.plot(frames, column(name), lw=1.0, label=f"{g} centroid - {reference_group} centroid")
    else:
        ax.plot(frames, column(f"{key}_centroid"), lw=1.0, label=f"{group} centroid")
    ax.set_ylabel("Energy [eV]")
    ax.set_title("Fragment-level alignment")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[2]
    ax.plot(frames, column(f"{key}_local_std"), lw=1.0, label=f"{group}-local std")
    ax.plot(frames, column(f"{key}_local_range"), lw=0.9, label=f"{group}-local range")
    ax.set_ylabel("Internal spread [eV]")
    ax.set_title(f"Internal {group} manifold spacing")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[3]
    steps = [s for s in result.step_rows if s["group"] == group and s["frame_gap"] == 1]
    sx = np.asarray([s["frame"] for s in steps])
    ax.plot(sx, [np.nan if s["d_mean"] is None else s["d_mean"] for s in steps], lw=0.9,
            label=f"d mean ({group}-local, shared bands)")
    ax.plot(sx, [np.nan if s["d_std"] is None else s["d_std"] for s in steps], lw=0.9,
            label=f"d std ({group}-local, shared bands)")
    cands = [c for c in result.candidates if c["group"] == group]
    if cands:
        ax.scatter([c["frame"] for c in cands], [c["d_mean"] for c in cands], s=22, zorder=4,
                   label="candidate coherent shift")
    threshold = result.provenance.thresholds.get("shift_threshold_eV")
    if threshold:
        ax.axhline(threshold, lw=0.6, ls="--", alpha=0.5)
        ax.axhline(-threshold, lw=0.6, ls="--", alpha=0.5)
    ax.set_ylabel("One-frame change [eV]")
    ax.set_xlabel("MD frame")
    ax.set_title("Coherent shift vs internal-spacing change")
    ax.legend(fontsize=8, frameon=False)
    for ax in axes:
        ax.grid(ls="--", lw=0.4, alpha=0.35)
    return _save(fig, Path(stem), dpi)
