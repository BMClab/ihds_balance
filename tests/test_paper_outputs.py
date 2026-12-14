"""Publication of a complete manuscript output set, including rollback on a late failure."""

import runpy
from pathlib import Path

import pytest


def test_publish_manuscript_outputs_rolls_back_and_retries(tmp_path: Path) -> None:
    pytest.importorskip("marimo")
    notebook = Path(__file__).resolve().parents[1] / "paper" / "paper_notebook.py"
    publish = runpy.run_path(str(notebook))["publish_manuscript_outputs"]
    stage, output = tmp_path / "stage", tmp_path / "out"
    stage.mkdir()
    output.mkdir()
    (output / "a.qmd").write_text("previous")
    (output / "notes.md").write_text("keep")
    (stage / "a.qmd").write_text("new")
    (stage / "b.qmd").write_text("new")
    (stage / "_variables.yml").write_text("complete")
    # The obstructing directory makes replacement fail after a.qmd has been installed.
    (output / "b.qmd").mkdir()
    with pytest.raises(OSError):
        publish(stage, output)
    assert (output / "a.qmd").read_text() == "previous"
    assert not (output / "_variables.yml").exists()
    (output / "b.qmd").rmdir()
    publish(stage, output)
    assert (output / "a.qmd").read_text() == "new"
    assert (output / "_variables.yml").read_text() == "complete"
    assert (output / "notes.md").read_text() == "keep"
