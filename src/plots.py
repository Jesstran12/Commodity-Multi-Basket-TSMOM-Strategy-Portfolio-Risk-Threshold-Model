"""Figures (F7.1–F7.5): the data behind each picture, and one builder per figure file.

The helpers at the top (``wealth_index``, ``drawdown_curve``, ``sensitivity_table``,
``cost_curves``, ``exposure_table``) are pure functions over pandas objects and carry the
hand-checked arithmetic; every figure builder takes their output and returns a matplotlib
``Figure`` without touching the disk, so a test can inspect axes, lines, bars and legends.
``save_figure`` is the one function here that writes: a PNG at ``DPI`` (PROJECT_LOG.md §13).
The ``figures`` stage in ``src/cli.py`` wires the two halves together for ``figures/``.

Every figure of strategy returns shows the gross and the net series (§13). Series are
drawn in the order of the frame's columns; the first five colours of ``PALETTE`` are the
strategy gross, the strategy net, the long-only basket, the vol-targeted basket and the
external index, matching the column order of the metrics table.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

from src.config import Config
from src.robustness import default_spec, matches

matplotlib.use("Agg")

DPI = 150
"""Resolution of every saved figure (§13)."""

FIGSIZE = (10.0, 5.5)
"""Default figure size in inches; two-panel figures widen or stack it."""

PALETTE = ("#6baed6", "#08306b", "#e6550d", "#31a354", "#737373", "#9e9ac8", "#dd3497")
"""Series colours, by column position (see the module docstring)."""

STRESS_GREY = "#bdbdbd"


def _colour(i: int) -> str:
    return PALETTE[i % len(PALETTE)]


# ------------------------------------------------------------------ pure helpers


def wealth_index(returns: pd.DataFrame) -> pd.DataFrame:
    """Growth of one unit for each column: ``cumprod(1 + r)`` over the column's life.

    ``returns`` is a frame of daily simple returns indexed by date, one column per series.
    Within a column's life (its first to its last non-NaN row) a missing day compounds as a
    zero return, so an index that skips a print carries flat; rows before the first and
    after the last valid return are NaN. Same index and columns as ``returns``.
    """
    out: dict[object, pd.Series] = {}
    for col in returns.columns:
        r = returns[col]
        first, last = r.first_valid_index(), r.last_valid_index()
        if first is None:
            out[col] = pd.Series(np.nan, index=returns.index, dtype=float)
            continue
        wealth = (1.0 + r.fillna(0.0)).cumprod()
        inside = (returns.index >= first) & (returns.index <= last)
        out[col] = wealth.where(inside)
    return pd.DataFrame(out, index=returns.index, columns=returns.columns)


def drawdown_curve(returns: pd.DataFrame) -> pd.DataFrame:
    """Each column's drawdown from its running peak, as a non-positive fraction.

    ``wealth / peak - 1`` with ``wealth`` from :func:`wealth_index` and ``peak`` its running
    maximum **with the starting wealth of 1 counted as a peak**, exactly the construction
    of ``metrics.max_drawdown`` (whose value is this curve's minimum). NaN outside the
    column's life. Same index and columns as ``returns``.
    """
    wealth = wealth_index(returns)
    peak = wealth.cummax().clip(lower=1.0)
    return wealth / peak - 1.0


def sensitivity_table(grid: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Net Sharpe by lookback (rows) and vol window (columns), the other parameters at
    their a-priori values, at ``cfg.costs.cost_bps``.

    ``grid`` is the robustness grid (``robustness.GRID_COLUMNS``). The trials kept are
    those whose ``estimator``, ``rebalance``, ``skip`` and ``lag`` equal the default's
    (:func:`robustness.default_spec`) at the default cost; rows and columns are sorted
    ascending and named ``lookback`` and ``vol_window``; a combination without a trial is
    NaN. Raises ``ValueError`` when no trial qualifies.
    """
    spec = default_spec(cfg)
    others = {k: v for k, v in spec.items() if k not in ("lookback", "vol_window")}
    rows = grid[matches(grid, {**others, "cost_bps": cfg.costs.cost_bps})]
    if len(rows) == 0:
        raise ValueError("no grid trial with the default estimator, rebalance, skip and lag")
    table = rows.pivot(index="lookback", columns="vol_window", values="sharpe")
    table = table.sort_index().sort_index(axis=1).astype(float)
    table.index = pd.Index([int(v) for v in table.index], name="lookback")
    table.columns = pd.Index([int(v) for v in table.columns], name="vol_window")
    return table


def cost_curves(grid: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Net Sharpe against the cost assumption: the default trial and the grid's spread.

    Indexed by ``cost_bps`` (ascending), columns exactly ``default`` (the default trial's
    ``sharpe`` at that cost), ``q25``, ``median`` and ``q75`` (``Series.quantile`` of every
    trial's ``sharpe`` at that cost, linear). Raises ``ValueError`` if the default trial is
    not in ``grid``.
    """
    mine = grid[matches(grid, default_spec(cfg))].set_index("cost_bps")["sharpe"].sort_index()
    if len(mine) == 0:
        raise ValueError("the default trial is not in the grid")
    by_cost = grid.groupby("cost_bps")["sharpe"]
    out = pd.DataFrame(
        {
            "default": mine,
            "q25": by_cost.quantile(0.25),
            "median": by_cost.median(),
            "q75": by_cost.quantile(0.75),
        }
    ).sort_index()
    out.index = out.index.astype(float).rename("cost_bps")
    return out


def exposure_table(positions: pd.DataFrame) -> pd.DataFrame:
    """The book's exposure day by day: ``gross_leverage`` (sum of absolute positions),
    ``net_leverage`` (plain sum), ``n_long`` and ``n_short`` (counts of positive and
    negative positions, ``int``). A row of NaNs gives zeros. Same index as ``positions``.
    """
    return pd.DataFrame(
        {
            "gross_leverage": positions.abs().sum(axis=1),
            "net_leverage": positions.sum(axis=1),
            "n_long": (positions > 0).sum(axis=1).astype(int),
            "n_short": (positions < 0).sum(axis=1).astype(int),
        },
        index=positions.index,
    )


# ---------------------------------------------------------------- figure builders


def _finite(value: object) -> bool:
    try:
        return math.isfinite(float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False


def equity_curve_figure(returns: pd.DataFrame, sharpes: Mapping[str, float]) -> Figure:
    """F7.1: growth of 1 on a log scale, one line per column of ``returns``.

    The legend labels each series ``"<name>: Sharpe <x.xx>"`` from ``sharpes`` (a series
    without a finite entry is labelled by its name alone).
    """
    wealth = wealth_index(returns)
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    for i, col in enumerate(wealth.columns):
        value = sharpes.get(col)
        label = f"{col}: Sharpe {float(value):.2f}" if _finite(value) else str(col)
        ax.plot(wealth.index, wealth[col], label=label, color=_colour(i), linewidth=1.2)
    ax.set_yscale("log")
    ax.set_ylabel("Growth of 1 (log scale)")
    ax.set_title("Equity curves: strategy gross and net of costs, and the three benchmarks")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper left")
    return fig


def drawdown_figure(returns: pd.DataFrame) -> Figure:
    """F7.2: drawdown from the running peak, one line per column of ``returns``, each
    shaded lightly below zero."""
    dd = drawdown_curve(returns)
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    for i, col in enumerate(dd.columns):
        ax.plot(dd.index, dd[col], label=str(col), color=_colour(i), linewidth=1.0)
        ax.fill_between(dd.index, dd[col].fillna(0.0), 0.0, color=_colour(i), alpha=0.12)
    ax.set_ylabel("Drawdown from peak")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(top=0.0)
    ax.set_title("Drawdowns")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    return fig


def param_sensitivity_figure(
    table: pd.DataFrame,
    curves: pd.DataFrame,
    default: tuple[int, int],
    cost_bps: float,
) -> Figure:
    """F7.3: left, the net Sharpe heatmap of :func:`sensitivity_table` with every cell
    annotated (``n/a`` where no trial exists) and the ``default`` ``(lookback,
    vol_window)`` cell outlined; right, :func:`cost_curves` as net Sharpe against cost
    bps: the default trial, the grid median and the interquartile band."""
    fig, (heat, lines) = plt.subplots(
        1, 2, figsize=(13.0, 5.5), layout="constrained", gridspec_kw={"width_ratios": [1.1, 1]}
    )
    values = table.to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    limit = float(np.max(np.abs(finite))) if finite.size else 1.0
    limit = limit if limit > 0 else 1.0
    image = heat.imshow(values, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    heat.set_xticks(range(len(table.columns)), labels=[str(c) for c in table.columns])
    heat.set_yticks(range(len(table.index)), labels=[str(r) for r in table.index])
    heat.set_xlabel("Vol window (days)")
    heat.set_ylabel("Lookback (days)")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            text = f"{v:.2f}" if np.isfinite(v) else "n/a"
            dark = np.isfinite(v) and abs(v) > 0.6 * limit
            heat.text(j, i, text, ha="center", va="center", color="white" if dark else "black")
    if default[0] in table.index and default[1] in table.columns:
        i = table.index.get_loc(default[0])
        j = table.columns.get_loc(default[1])
        heat.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, lw=2.5, edgecolor="black"))
    heat.set_title(
        f"Net Sharpe at {cost_bps:g} bps, other parameters a priori (default cell outlined)"
    )
    fig.colorbar(image, ax=heat, label="Net Sharpe", shrink=0.85)

    x = curves.index.to_numpy(dtype=float)
    lines.fill_between(
        x, curves["q25"], curves["q75"], color=STRESS_GREY, alpha=0.5, label="Grid interquartile"
    )
    lines.plot(x, curves["median"], color="#636363", marker="o", label="Grid median")
    lines.plot(x, curves["default"], color=PALETTE[1], marker="o", lw=2, label="Default trial")
    lines.axhline(0.0, color="black", lw=0.8)
    lines.set_xlabel("One-way cost (bps per unit traded)")
    lines.set_ylabel("Sharpe (net)")
    lines.set_xticks(x)
    lines.set_title("Sharpe against the cost assumption (0 bps is gross)")
    lines.grid(alpha=0.3)
    lines.legend(loc="best")
    return fig


def returns_by_subperiod_figure(
    blocks: pd.DataFrame, years: pd.DataFrame, series: Sequence[str]
) -> Figure:
    """F7.4: top, annualised return by calendar block (grouped bars, one per name in
    ``series``, blocks in their order of appearance in ``blocks``); bottom, the compounded
    return of each calendar year of ``years`` (indexed by year, one column per series).

    ``blocks`` is ``subperiods.block_stats``'s output, ``years`` is
    ``subperiods.calendar_year_returns``'s. Raises ``ValueError`` if a name in ``series``
    is missing from either.
    """
    names = list(series)
    known = set(blocks["series"].unique()) & set(years.columns)
    missing = [s for s in names if s not in known]
    if missing:
        raise ValueError(f"series not in the blocks and years tables: {missing}")
    order = list(dict.fromkeys(blocks["block"]))
    by_block = blocks.pivot(index="block", columns="series", values="ann_return").loc[order, names]
    by_year = years[names]

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10.0, 8.0), layout="constrained")
    width = 0.8 / len(names)
    for ax, frame, title, xlabel in (
        (top, by_block, "Annualised return by calendar block (fixed a priori)", "Block"),
        (bottom, by_year, "Compounded return by calendar year", "Year"),
    ):
        x = np.arange(len(frame.index))
        for k, name in enumerate(names):
            offset = (k - (len(names) - 1) / 2) * width
            ax.bar(
                x + offset, frame[name].to_numpy(dtype=float), width, label=name, color=_colour(k)
            )
        ax.axhline(0.0, color="black", lw=0.8)
        ax.set_xticks(x, labels=[str(v) for v in frame.index])
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", alpha=0.3)
    bottom.tick_params(axis="x", labelrotation=90)
    top.legend(loc="best")
    return fig


def rolling_sharpe_figure(rolling: pd.DataFrame, years: int) -> Figure:
    """F7.5: the trailing ``years``-year Sharpe ratio, one line per column of ``rolling``
    (``subperiods.rolling_sharpe``'s output), with a line at zero."""
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    for i, col in enumerate(rolling.columns):
        ax.plot(rolling.index, rolling[col], label=str(col), color=_colour(i), linewidth=1.0)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_ylabel("Sharpe (annualised)")
    ax.set_title(f"Rolling {years}-year Sharpe ratio (each window dated by its last day)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    return fig


def is_oos_figure(net: pd.DataFrame, gross: pd.DataFrame, is_end: str, oos_start: str) -> Figure:
    """F7.5: in-sample and out-of-sample Sharpe per lookback, gross and net, as grouped
    bars; the selected lookback and the a-priori one are marked above the bars.

    ``net`` and ``gross`` are ``robustness.is_oos`` tables (indexed by ``lookback``,
    columns ``sharpe_is``, ``sharpe_oos``, ``selected``, ``default``, ...), the net one at
    the default cost and the gross one at zero cost. The selection marks come from ``net``.
    """
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    lookbacks = list(net.index)
    gross = gross.reindex(lookbacks)
    x = np.arange(len(lookbacks))
    width = 0.2
    bars = (
        ("Gross, in sample", gross["sharpe_is"], PALETTE[0], "//"),
        ("Gross, out of sample", gross["sharpe_oos"], PALETTE[0], None),
        ("Net, in sample", net["sharpe_is"], PALETTE[1], "//"),
        ("Net, out of sample", net["sharpe_oos"], PALETTE[1], None),
    )
    for k, (label, values, colour, hatch) in enumerate(bars):
        offset = (k - 1.5) * width
        ax.bar(
            x + offset,
            values.to_numpy(dtype=float),
            width,
            label=label,
            color=colour,
            hatch=hatch,
            edgecolor="white",
        )
    ax.axhline(0.0, color="black", lw=0.8)
    top = np.nanmax(np.abs(np.concatenate([b[1].to_numpy(dtype=float) for b in bars])))
    top = top if np.isfinite(top) and top > 0 else 1.0
    for i, lb in enumerate(lookbacks):
        marks = []
        if bool(net.loc[lb, "selected"]):
            marks.append("selected in sample")
        if bool(net.loc[lb, "default"]):
            marks.append("a priori")
        if marks:
            ax.text(i, top * 1.05, "\n".join(marks), ha="center", va="bottom", fontsize=9)
    ax.set_ylim(top=top * 1.35)
    ax.set_xticks(x, labels=[str(lb) for lb in lookbacks])
    ax.set_xlabel("Lookback (days)")
    ax.set_ylabel("Sharpe")
    ax.set_title(
        f"Lookback selected in sample (to {is_end}), measured out of sample (from {oos_start})"
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", ncols=2)
    return fig


def exposure_figure(exposure: pd.DataFrame, cap: float) -> Figure:
    """F7.5: top, gross and net leverage over time with the leverage ``cap`` drawn;
    bottom, the number of long positions (above zero) and short positions (below zero).
    ``exposure`` is :func:`exposure_table`'s output."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10.0, 7.5), layout="constrained", sharex=True)
    idx = exposure.index
    top.plot(idx, exposure["gross_leverage"], color=PALETTE[1], lw=1.0, label="Gross leverage")
    top.plot(idx, exposure["net_leverage"], color=PALETTE[2], lw=0.8, label="Net leverage")
    top.axhline(cap, color="black", lw=1.0, linestyle="--", label=f"Leverage cap {cap:g}x")
    top.axhline(0.0, color="black", lw=0.6)
    top.set_ylabel("Sum of positions")
    top.set_title("Exposure: leverage (top) and long/short counts (bottom)")
    top.grid(alpha=0.3)
    top.legend(loc="upper left")

    bottom.fill_between(idx, 0, exposure["n_long"], step="post", color=PALETTE[3], label="Long")
    bottom.fill_between(idx, 0, -exposure["n_short"], step="post", color=PALETTE[2], label="Short")
    bottom.axhline(0.0, color="black", lw=0.6)
    bottom.set_ylabel("Instruments")
    bottom.grid(alpha=0.3)
    bottom.legend(loc="upper left")
    return fig


# ------------------------------------------------------------------------- saving


def save_figure(fig: Figure, path: str | Path) -> Path:
    """Write ``fig`` to ``path`` as a PNG at ``DPI`` (parent directories created), close
    it, and return the path. The file carries no timestamp, so two saves of the same
    figure are byte-identical (the §8 determinism test covers the stage)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, format="png", metadata={"Software": None})
    plt.close(fig)
    return out


__all__ = [
    "DPI",
    "FIGSIZE",
    "PALETTE",
    "cost_curves",
    "drawdown_curve",
    "drawdown_figure",
    "equity_curve_figure",
    "exposure_figure",
    "exposure_table",
    "is_oos_figure",
    "param_sensitivity_figure",
    "returns_by_subperiod_figure",
    "rolling_sharpe_figure",
    "save_figure",
    "sensitivity_table",
    "wealth_index",
]
