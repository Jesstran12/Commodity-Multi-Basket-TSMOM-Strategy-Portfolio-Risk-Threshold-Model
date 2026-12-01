"""Phase 7 figures (F7.1–F7.5): the pure data helpers behind each figure, hand-computed on
tiny inputs, and the figure builders themselves checked for the properties the pictures
must have (log scale, one line per series, the legend's Sharpe, bars that mix signs, a
drawdown that never goes above zero) rather than for pixels. ``save_figure`` is checked to
write a PNG at 150 dpi. Nothing here touches ``data/`` or the network.
"""

import matplotlib
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.config import load_config
from src.metrics import max_drawdown
from src.plots import (
    DPI,
    cost_curves,
    drawdown_curve,
    drawdown_figure,
    equity_curve_figure,
    exposure_figure,
    exposure_table,
    is_oos_figure,
    param_sensitivity_figure,
    returns_by_subperiod_figure,
    rolling_sharpe_figure,
    save_figure,
    sensitivity_table,
    wealth_index,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATES = pd.bdate_range("2020-01-01", periods=6)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


# ---------------------------------------------------------------------- wealth_index


class TestWealthIndex:
    def test_compounds_from_one(self):
        r = pd.DataFrame({"a": [0.1, -0.1, 0.0, 0.5, 0.0, 0.0]}, index=DATES)
        w = wealth_index(r)
        expected = [1.1, 0.99, 0.99, 1.485, 1.485, 1.485]
        np.testing.assert_allclose(w["a"].to_numpy(), expected)

    def test_interior_gap_carries_wealth_flat(self):
        r = pd.DataFrame({"a": [0.1, np.nan, 0.1, 0.0, 0.0, 0.0]}, index=DATES)
        w = wealth_index(r)
        np.testing.assert_allclose(w["a"].to_numpy(), [1.1, 1.1, 1.21, 1.21, 1.21, 1.21])

    def test_outside_the_life_is_nan(self):
        r = pd.DataFrame({"a": [np.nan, 0.1, 0.1, np.nan, np.nan, np.nan]}, index=DATES)
        w = wealth_index(r)
        assert np.isnan(w["a"].iloc[0])
        np.testing.assert_allclose(w["a"].iloc[1:3].to_numpy(), [1.1, 1.21])
        assert w["a"].iloc[3:].isna().all()

    def test_keeps_index_and_columns(self):
        r = pd.DataFrame({"x": [0.0] * 6, "y": [0.01] * 6}, index=DATES)
        w = wealth_index(r)
        assert w.index.equals(r.index) and list(w.columns) == ["x", "y"]

    def test_does_not_modify_the_input(self):
        r = pd.DataFrame({"a": [0.1, np.nan, 0.1, 0.0, 0.0, 0.0]}, index=DATES)
        before = r.copy()
        wealth_index(r)
        assert_frame_equal(r, before)


# -------------------------------------------------------------------- drawdown_curve


class TestDrawdownCurve:
    def test_hand_computed(self):
        r = pd.DataFrame({"a": [0.1, -0.5, 0.0, 1.0, 0.1, -0.1]}, index=DATES)
        d = drawdown_curve(r)
        # wealth: 1.1, 0.55, 0.55, 1.1, 1.21, 1.089; peaks: 1.1, 1.1, 1.1, 1.1, 1.21, 1.21
        expected = [0.0, -0.5, -0.5, 0.0, 0.0, -0.1]
        np.testing.assert_allclose(d["a"].to_numpy(), expected)

    def test_a_first_day_loss_is_a_drawdown(self):
        r = pd.DataFrame({"a": [-0.2, 0.0, 0.0, 0.0, 0.0, 0.0]}, index=DATES)
        assert drawdown_curve(r)["a"].iloc[0] == pytest.approx(-0.2)

    def test_never_above_zero_and_minimum_is_max_drawdown(self):
        rng = np.random.default_rng(0)
        r = pd.DataFrame({"a": rng.normal(0, 0.02, 500)}, index=pd.bdate_range("2000", periods=500))
        d = drawdown_curve(r)
        assert (d["a"] <= 0).all()
        assert d["a"].min() == pytest.approx(max_drawdown(r["a"]))

    def test_nan_outside_the_life(self):
        r = pd.DataFrame({"a": [np.nan, 0.1, -0.1, np.nan, np.nan, np.nan]}, index=DATES)
        d = drawdown_curve(r)
        assert np.isnan(d["a"].iloc[0]) and d["a"].iloc[3:].isna().all()
        np.testing.assert_allclose(d["a"].iloc[1:3].to_numpy(), [0.0, -0.1])


# ------------------------------------------------------------------ grid helpers


def tiny_grid() -> pd.DataFrame:
    """Two lookbacks x two vol windows, defaults otherwise, at two costs; one off-default
    trial (daily) that must be ignored by the heatmap."""
    rows = []
    for lb, vw, s in [(126, 20, 0.1), (126, 60, 0.2), (252, 20, 0.3), (252, 60, 0.4)]:
        for cost, shift in [(0.0, 0.05), (5.0, 0.0)]:
            rows.append(
                {
                    "lookback": lb,
                    "vol_window": vw,
                    "estimator": "rolling",
                    "rebalance": "monthly",
                    "skip": 0,
                    "lag": 1,
                    "cost_bps": cost,
                    "sharpe": s + shift,
                }
            )
    for cost, s in [(0.0, 0.95), (5.0, 0.9)]:
        rows.append(
            {
                "lookback": 252,
                "vol_window": 60,
                "estimator": "rolling",
                "rebalance": "daily",
                "skip": 0,
                "lag": 1,
                "cost_bps": cost,
                "sharpe": s,
            }
        )
    return pd.DataFrame(rows)


class TestSensitivityTable:
    def test_pivots_net_sharpe_at_the_default_cost(self):
        cfg = load_config()  # cost 5 bps, rolling / monthly / skip 0 / lag 1
        t = sensitivity_table(tiny_grid(), cfg)
        assert list(t.index) == [126, 252] and list(t.columns) == [20, 60]
        assert t.index.name == "lookback" and t.columns.name == "vol_window"
        np.testing.assert_allclose(t.to_numpy(), [[0.1, 0.2], [0.3, 0.4]])

    def test_ignores_off_default_trials(self):
        t = sensitivity_table(tiny_grid(), load_config())
        assert t.loc[252, 60] == pytest.approx(0.4)  # not the daily trial's 0.9

    def test_missing_cells_are_nan(self):
        g = tiny_grid()
        g = g[~((g["lookback"] == 126) & (g["vol_window"] == 20))]
        t = sensitivity_table(g, load_config())
        assert np.isnan(t.loc[126, 20]) and t.loc[126, 60] == pytest.approx(0.2)

    def test_no_candidate_raises(self):
        cfg = load_config(overrides={"costs.cost_bps": 99})
        with pytest.raises(ValueError):
            sensitivity_table(tiny_grid(), cfg)


class TestCostCurves:
    def test_default_and_grid_quantiles_per_cost(self):
        c = cost_curves(tiny_grid(), load_config())
        assert list(c.index) == [0.0, 5.0] and c.index.name == "cost_bps"
        assert list(c.columns) == ["default", "q25", "median", "q75"]
        assert c.loc[5.0, "default"] == pytest.approx(0.4)
        # at 5 bps the five trials' Sharpes are 0.1, 0.2, 0.3, 0.4, 0.9
        assert c.loc[5.0, "median"] == pytest.approx(0.3)
        assert c.loc[5.0, "q25"] == pytest.approx(0.2)
        assert c.loc[5.0, "q75"] == pytest.approx(0.4)
        assert c.loc[0.0, "default"] == pytest.approx(0.45)

    def test_default_missing_raises(self):
        cfg = load_config(overrides={"signal.lookback": 63})
        with pytest.raises(ValueError):
            cost_curves(tiny_grid(), cfg)


# -------------------------------------------------------------------- exposure_table


class TestExposureTable:
    def test_hand_computed(self):
        p = pd.DataFrame(
            {"a": [0.5, -0.5, np.nan], "b": [0.25, 0.0, np.nan], "c": [-1.0, 1.0, np.nan]},
            index=DATES[:3],
        )
        e = exposure_table(p)
        assert list(e.columns) == ["gross_leverage", "net_leverage", "n_long", "n_short"]
        np.testing.assert_allclose(e["gross_leverage"].to_numpy(), [1.75, 1.5, 0.0])
        np.testing.assert_allclose(e["net_leverage"].to_numpy(), [-0.25, 0.5, 0.0])
        assert e["n_long"].tolist() == [2, 1, 0] and e["n_short"].tolist() == [1, 1, 0]
        assert e["n_long"].dtype.kind == "i" and e["n_short"].dtype.kind == "i"
        assert e.index.equals(p.index)


# ------------------------------------------------------------------ figure builders


def five_series() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2010-01-01", periods=300)
    names = ["Strategy (gross)", "Strategy (net)", "EW long-only (net)", "EW vt (net)", "IDX"]
    r = pd.DataFrame(rng.normal(0.0003, 0.01, (300, 5)), index=idx, columns=names)
    r["Strategy (net)"] = r["Strategy (gross)"] - 0.0001
    r.loc[idx[-10:], "IDX"] = np.nan  # the index stops printing early
    return r


class TestEquityCurveFigure:
    def test_log_scale_one_line_per_series_and_sharpe_in_legend(self):
        r = five_series()
        sharpes = {c: 0.1 * i for i, c in enumerate(r.columns)}
        fig = equity_curve_figure(r, sharpes)
        ax = fig.axes[0]
        assert ax.get_yscale() == "log"
        assert len(ax.get_lines()) == 5
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert labels[0].startswith("Strategy (gross)") and "Sharpe 0.00" in labels[0]
        assert "Sharpe 0.10" in labels[1]

    def test_net_sits_below_gross(self):
        r = five_series()
        fig = equity_curve_figure(r, dict.fromkeys(r.columns, 0.0))
        gross, net = (line.get_ydata() for line in fig.axes[0].get_lines()[:2])
        assert (np.asarray(net)[1:] < np.asarray(gross)[1:]).all()

    def test_missing_sharpe_still_labels_the_line(self):
        r = five_series()
        fig = equity_curve_figure(r, {})
        labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        assert labels[-1] == "IDX"


class TestDrawdownFigure:
    def test_one_line_per_series_all_at_or_below_zero(self):
        r = five_series().iloc[:, :3]
        fig = drawdown_figure(r)
        ax = fig.axes[0]
        assert len(ax.get_lines()) == 3
        for line in ax.get_lines():
            y = np.asarray(line.get_ydata(), dtype=float)
            assert (y[~np.isnan(y)] <= 0).all()
        assert ax.get_legend() is not None


class TestParamSensitivityFigure:
    def test_heatmap_cells_annotated_and_cost_lines(self):
        cfg = load_config()
        g = tiny_grid()
        table, curves = sensitivity_table(g, cfg), cost_curves(g, cfg)
        fig = param_sensitivity_figure(table, curves, (252, 60), cfg.costs.cost_bps)
        heat, lines = fig.axes[0], fig.axes[1]
        assert len(heat.get_images()) == 1
        texts = [t.get_text() for t in heat.texts]
        assert "0.40" in texts and len(texts) == 4
        assert len(lines.get_lines()) >= 2  # the default and the grid median
        labels = [t.get_text() for t in lines.get_legend().get_texts()]
        assert any("efault" in lab for lab in labels)

    def test_nan_cell_is_marked_not_crashed(self):
        cfg = load_config()
        g = tiny_grid()
        g = g[~((g["lookback"] == 126) & (g["vol_window"] == 20))]
        fig = param_sensitivity_figure(
            sensitivity_table(g, cfg), cost_curves(g, cfg), (252, 60), cfg.costs.cost_bps
        )
        texts = [t.get_text() for t in fig.axes[0].texts]
        assert "n/a" in texts


def tiny_blocks() -> pd.DataFrame:
    rows = []
    for block in ["2010-2012", "2013-present"]:
        for series, ret in [("Strategy (gross)", 0.05), ("Strategy (net)", 0.04), ("EW", -0.02)]:
            rows.append({"block": block, "series": series, "ann_return": ret, "sharpe": ret * 5})
    return pd.DataFrame(rows)


def tiny_years() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Strategy (gross)": [0.1, -0.05, 0.2],
            "Strategy (net)": [0.09, -0.06, 0.19],
            "EW": [0.0, 0.1, -0.1],
        },
        index=pd.Index([2010, 2011, 2012], name="year"),
    )


class TestReturnsBySubperiodFigure:
    def test_two_panels_with_grouped_bars(self):
        series = ["Strategy (gross)", "Strategy (net)", "EW"]
        fig = returns_by_subperiod_figure(tiny_blocks(), tiny_years(), series)
        blocks_ax, years_ax = fig.axes[0], fig.axes[1]
        assert len(blocks_ax.patches) == 2 * 3
        assert len(years_ax.patches) == 3 * 3
        heights = [p.get_height() for p in years_ax.patches]
        assert min(heights) < 0 < max(heights)
        assert blocks_ax.get_legend() is not None

    def test_unknown_series_raises(self):
        with pytest.raises(ValueError):
            returns_by_subperiod_figure(tiny_blocks(), tiny_years(), ["nope"])


class TestRollingSharpeFigure:
    def test_one_line_per_series_and_zero_line(self):
        r = five_series()
        rolling = r.rolling(60).mean() / r.rolling(60).std() * np.sqrt(252)
        fig = rolling_sharpe_figure(rolling, 3)
        ax = fig.axes[0]
        zero = [ln for ln in ax.get_lines() if np.allclose(ln.get_ydata(), 0)]
        assert len(zero) == 1, "a horizontal line at Sharpe 0"
        assert len(ax.get_lines()) - len(zero) == 5
        assert "3-year" in ax.get_title()


def tiny_is_oos(shift: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sharpe_is": [0.2 + shift, 0.3 + shift],
            "sharpe_oos": [-0.1 + shift, 0.4 + shift],
            "degradation": [0.3, -0.1],
            "n_days_is": [100, 100],
            "n_days_oos": [50, 50],
            "selected": [False, True],
            "default": [False, True],
        },
        index=pd.Index([126, 252], name="lookback"),
    )


class TestIsOosFigure:
    def test_gross_and_net_bars_per_lookback(self):
        fig = is_oos_figure(tiny_is_oos(), tiny_is_oos(0.05), "2012-12-31", "2013-01-01")
        ax = fig.axes[0]
        # two lookbacks x (IS, OOS) x (gross, net)
        assert len(ax.patches) >= 8
        labels = [t.get_text() for t in ax.get_legend().get_texts()]
        assert any("gross" in lab.lower() for lab in labels)
        assert any("net" in lab.lower() for lab in labels)
        assert "2012-12-31" in ax.get_title()


class TestExposureFigure:
    def test_two_panels_with_the_cap(self):
        p = pd.DataFrame(
            {"a": [0.5, -0.5, 0.2], "b": [0.25, 0.0, -0.1], "c": [-1.0, 1.0, 0.0]}, index=DATES[:3]
        )
        fig = exposure_figure(exposure_table(p), cap=3.0)
        lev_ax, count_ax = fig.axes[0], fig.axes[1]
        cap_lines = [ln for ln in lev_ax.get_lines() if np.allclose(ln.get_ydata(), 3.0)]
        assert cap_lines, "the leverage cap must be drawn"
        assert len(count_ax.patches) > 0 or len(count_ax.collections) > 0


# ---------------------------------------------------------------------- save_figure


class TestSaveFigure:
    def test_writes_a_png_at_150_dpi(self, tmp_path):
        assert DPI == 150
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.plot([0, 1], [0, 1])
        out = save_figure(fig, tmp_path / "sub" / "x.png")
        assert out == tmp_path / "sub" / "x.png"
        data = out.read_bytes()
        assert data[:8] == b"\x89PNG\r\n\x1a\n"
        # 4 x 3 inches at 150 dpi, before bbox tightening would change it, is 600 x 450;
        # the IHDR chunk's width sits at bytes 16-20
        width = int.from_bytes(data[16:20], "big")
        assert width == 600

    def test_closes_the_figure(self, tmp_path):
        fig, _ = plt.subplots()
        save_figure(fig, tmp_path / "y.png")
        assert fig.number not in plt.get_fignums()

    def test_is_deterministic(self, tmp_path):
        for name in ("a", "b"):
            fig, ax = plt.subplots()
            ax.plot([0, 1, 2], [1, 3, 2])
            save_figure(fig, tmp_path / f"{name}.png")
        assert (tmp_path / "a.png").read_bytes() == (tmp_path / "b.png").read_bytes()
