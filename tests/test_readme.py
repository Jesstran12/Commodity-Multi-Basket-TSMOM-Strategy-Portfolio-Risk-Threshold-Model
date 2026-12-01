"""Phase 8 (F8.1, F8.3): the README carries the write-up PROJECT_LOG.md §6 and §10 promise.

Every number quoted in the prose must be the one in ``results/``; the rigor checklist must
cite a file or test for each of its eight items; the limitations section must name each
known data limitation. The injected metrics table is cut out before the prose is checked,
so the checks are on what was written, not on what ``make report`` pasted in.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
METRICS = ROOT / "results" / "metrics.json"

START, END = "<!-- METRICS:START -->", "<!-- METRICS:END -->"


@pytest.fixture(scope="module")
def text() -> str:
    return README.read_text()


@pytest.fixture(scope="module")
def prose(text: str) -> str:
    """The README without the injected metrics table."""
    head, _, rest = text.partition(START)
    _, _, tail = rest.partition(END)
    return head + tail


@pytest.fixture(scope="module")
def metrics() -> dict[str, dict[str, object]]:
    return json.loads(METRICS.read_text())


def section(text: str, heading: str) -> str:
    """The body of the ``## <heading>`` section (to the next ``## ``); '' if absent."""
    match = re.search(rf"^## {re.escape(heading)}\s*$(.*?)(?=^## |\Z)", text, re.S | re.M)
    return match.group(1) if match else ""


class TestStructure:
    def test_metrics_markers_appear_once_each(self, text):
        assert text.count(START) == 1
        assert text.count(END) == 1

    def test_required_sections_exist(self, text):
        for heading in (
            "Method",
            "Results",
            "Robustness",
            "Inference",
            "Limitations",
            "Reproduce",
            "Rigor checklist",
        ):
            assert section(text, heading).strip(), heading

    def test_reproduce_names_the_pipeline_and_the_notebook(self, text):
        body = section(text, "Reproduce")
        assert "make all" in body
        assert "make notebook" in body
        assert "make lint test" in body


class TestNumbersAreTheResultsFiles:
    def test_headline_sharpe_gross_and_net(self, prose, metrics):
        assert f"{metrics['Strategy (net)']['sharpe']:.2f}" in prose
        assert f"{metrics['Strategy (gross)']['sharpe']:.2f}" in prose

    def test_max_drawdown_net(self, prose, metrics):
        assert f"{metrics['Strategy (net)']['max_drawdown']:.2%}" in prose

    def test_trial_count_hurdle_and_deflated_sharpe(self, prose, metrics):
        net = metrics["Strategy (net)"]
        assert str(net["n_trials"]) in prose
        assert f"{net['sharpe_hurdle']:.2f}" in prose
        assert "Deflated Sharpe" in prose
        assert f"{net['dsr']:.3f}" in prose

    def test_inference_numbers(self, prose, metrics):
        net = metrics["Strategy (net)"]
        assert f"{net['sharpe_t_stat']:.2f}" in prose
        assert f"{net['sharpe_ci_low']:.2f}" in prose
        assert f"{net['sharpe_ci_high']:.2f}" in prose
        assert f"{net['psr']:.3f}" in prose

    def test_benchmark_sharpes(self, prose, metrics):
        assert f"{metrics['EW long-only (net)']['sharpe']:.2f}" in prose
        assert f"{metrics['^BCOM']['sharpe']:.2f}" in prose


class TestEveryStrategyTableShowsGrossAndNet:
    def test_tables(self, text):
        headers = [
            line
            for line in text.splitlines()
            if line.startswith("|") and "Strategy" in line and "---" not in line
        ]
        assert headers, "no strategy table found"
        for header in headers:
            assert "gross" in header.lower() and "net" in header.lower(), header


class TestLimitations:
    @pytest.mark.parametrize(
        "needle",
        [
            "roll",
            "negative",
            "clip",
            "forward-fill",
            "gap",
            "liquid",
            "intraday",
            "bid/ask",
            "margin",
        ],
    )
    def test_each_known_limitation_is_named(self, text, needle):
        assert needle in section(text, "Limitations").lower(), needle


class TestRigorChecklist:
    def test_eight_items_each_citing_a_file_or_test_and_none_todo(self, text):
        body = section(text, "Rigor checklist")
        items: list[str] = []
        for line in body.splitlines():
            if re.match(r"^\s*(?:[-*]|\d+\.)\s", line):
                items.append(line)
            elif items and line.startswith("   "):
                items[-1] += " " + line.strip()  # a wrapped item continues on indented lines
        assert len(items) == 8, items
        for item in items:
            assert "TODO" not in item, item
            assert re.search(r"`(tests/[\w/]+\.py(?:::\w+)*|src/\w+\.py)`", item), item
