"""Phase 8 (F8.2): the narrative notebook exists, is valid, imports ``src/``, loads
``results/`` and holds no logic of its own (PROJECT_LOG.md §6, §13)."""

from __future__ import annotations

import ast
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "strategy.ipynb"
MAKEFILE = ROOT / "Makefile"


@pytest.fixture(scope="module")
def notebook():
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(nb)
    return nb


@pytest.fixture(scope="module")
def code(notebook) -> list[str]:
    return [cell.source for cell in notebook.cells if cell.cell_type == "code"]


def _python(source: str) -> str:
    """Drop IPython line magics so the cell parses as plain Python."""
    return "\n".join(
        line for line in source.splitlines() if not line.lstrip().startswith(("%", "!"))
    )


class TestNotebook:
    def test_exists_and_validates(self, notebook):
        assert notebook.nbformat == 4
        assert any(cell.cell_type == "markdown" for cell in notebook.cells)

    def test_imports_src_and_loads_results(self, code):
        joined = "\n".join(code)
        assert "from src" in joined or "import src" in joined
        assert "results" in joined

    def test_every_code_cell_parses(self, code):
        for source in code:
            ast.parse(_python(source))

    def test_no_functions_or_classes_are_defined(self, code):
        for source in code:
            for node in ast.walk(ast.parse(_python(source))):
                assert not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))

    def test_never_touches_the_network(self, code):
        joined = "\n".join(code)
        assert "yfinance" not in joined
        assert "run_data" not in joined

    def test_makefile_executes_it_headless(self):
        text = MAKEFILE.read_text()
        assert "nbconvert" in text
        assert "--execute" in text
        assert "notebooks/strategy.ipynb" in text
