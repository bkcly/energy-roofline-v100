"""The reproduction notebook builds, and every code cell is valid Python."""

import sys
from pathlib import Path

NB_DIR = Path(__file__).resolve().parents[1] / "notebook"


def test_notebook_cells_compile(tmp_path, monkeypatch):
    sys.path.insert(0, str(NB_DIR))
    import build_notebook

    monkeypatch.setattr(build_notebook, "NB", tmp_path / "reproduce.ipynb")
    build_notebook.main(["--no-run"])
    import nbformat

    nb = nbformat.read(tmp_path / "reproduce.ipynb", as_version=4)
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code) >= 10
    for i, c in enumerate(code):
        compile(c.source, f"cell {i}", "exec")
    checks = sum(c.source.count("check(") for c in code)
    assert checks >= 20  # check() calls in the source (33 checks when run, some in loops)
