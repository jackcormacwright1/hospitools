"""The example notebook must keep running as the package changes."""

from pathlib import Path

import pytest

import hospitools as ht

NOTEBOOK = Path(__file__).parent.parent / "examples" / "first_look.ipynb"


def test_the_example_notebook_runs_from_top_to_bottom():
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    pytest.importorskip("matplotlib")
    if not NOTEBOOK.exists():
        pytest.skip("the examples folder is not part of this install")
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbclient.NotebookClient(notebook, timeout=600, kernel_name="python3").execute()  # raises if any cell fails
    outputs = [output for cell in notebook.cells if cell.cell_type == "code" for output in cell.outputs]
    assert not [output for output in outputs if output.output_type == "error"]
    assert sum("image/png" in output.get("data", {}) for output in outputs) >= 6  # the charts were drawn


def test_the_first_tutorial_is_the_example_notebook_without_its_outputs():
    nbformat = pytest.importorskip("nbformat")
    if not NOTEBOOK.exists():
        pytest.skip("the examples folder is not part of this install")
    shipped = nbformat.read(Path(ht.__file__).parent / "tutorials" / "01_first_look.ipynb", as_version=4)
    shown = nbformat.read(NOTEBOOK, as_version=4)
    assert [cell.source for cell in shipped.cells] == [cell.source for cell in shown.cells]
    assert not any(cell.get("outputs") for cell in shipped.cells)  # run `python dev/build_notebooks.py` after a change


@pytest.mark.parametrize("name", ["02_your_own_table.ipynb", "03_more_tools.ipynb", "05_change_and_targets.ipynb", "06_waiting_lists.ipynb", "07_theatre_sessions.ipynb"])
def test_the_tutorials_run_in_the_folder_demo_writes(tmp_path, name):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    pytest.importorskip("matplotlib")
    folder = ht.demo(tmp_path / "demo")
    notebook = nbformat.read(folder / name, as_version=4)
    nbclient.NotebookClient(notebook, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(folder)}}).execute()
    outputs = [output for cell in notebook.cells if cell.cell_type == "code" for output in cell.outputs]
    assert not [output for output in outputs if output.output_type == "error"]
    assert any("image/png" in output.get("data", {}) for output in outputs)


def test_the_shipped_tutorials_are_what_the_builder_makes():
    # a tutorial edited in the builder and not rebuilt would ship out of date
    import runpy

    nbformat = pytest.importorskip("nbformat")
    pytest.importorskip("nbclient")
    builder = Path(__file__).parent.parent / "dev" / "build_notebooks.py"
    if not builder.exists():
        pytest.skip("the dev folder is not part of this install")
    built = runpy.run_path(str(builder), run_name="not_main")["notebooks"]
    for name, notebook in built.items():
        shipped = nbformat.read(Path(ht.__file__).parent / "tutorials" / name, as_version=4)
        assert [cell.source for cell in shipped.cells] == [cell.source for cell in notebook.cells], f"run python dev/build_notebooks.py: {name} is stale"
