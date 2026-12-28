"""help() and demo(): someone who only installed the package can find their way in."""

import subprocess
import sys

import pandas as pd
import pytest

import hospitools as ht
from hospitools.__main__ import main
from hospitools.guide import _TOOLS, REPOSITORY


def test_help_says_what_it_answers_what_it_needs_and_when_it_will_not_work(capsys):
    ht.help()
    said = capsys.readouterr().out
    assert ht.__version__ in said and REPOSITORY in said and 'ht.demo("hospitools-demo")' in said
    for heading in ("## Questions it answers", "## What you need to bring", "## When it will not work"):
        assert heading in said
    assert said.index("## Questions it answers") < said.index("## What you need to bring") < said.index("## When it will not work")
    assert len(said.split()) < 650  # it has to be readable in about a minute
    for name, _ in _TOOLS:
        assert f"`{name}`" in said and callable(getattr(ht, name))


def test_help_on_one_tool_and_the_whole_guide(capsys):
    ht.help("guide")
    guide = capsys.readouterr().out
    for name, _ in _TOOLS:
        assert f"\n## {name}\n" in guide
        ht.help(name)
        one = capsys.readouterr().out
        assert one.startswith(f"## {name}\n") and "**Question.**" in one and "Will not work when" in one
        assert "## every tool" in one and f"help(hospitools.{name})" in one
        assert not [other for other, _ in _TOOLS if other != name and f"\n## {other}\n" in one]
    with pytest.raises(ValueError, match="no help on 'bedz'"):
        ht.help("bedz")


def test_the_guide_names_only_arguments_that_exist():
    # every `name=` or `name` in code marks within a tool's section must be one of that tool's arguments
    import inspect
    import re

    from hospitools.guide import _read

    sections = ("\n" + _read("GUIDE.md")).split("\n## ")
    for name, _ in _TOOLS:
        section = next(s for s in sections if s.startswith(name + "\n"))
        arguments = set(inspect.signature(getattr(ht, name)).parameters)
        named = set(re.findall(r"`([a-z_]+)(?:=[^`]*)?`", section)) - {n for n, _ in _TOOLS}
        assert named <= arguments, (name, sorted(named - arguments))


def test_help_names_every_tool(capsys):
    ht.help()
    said = capsys.readouterr().out
    # nothing callable and public is missing from the list
    tools = {n for n in ht.__all__ if callable(getattr(ht, n)) and getattr(getattr(ht, n), "__annotations__", {}).get("return") == "Result"}
    assert tools == {name for name, _ in _TOOLS}


def test_demo_writes_notebooks_and_data_that_the_tools_can_read(tmp_path, capsys):
    folder = ht.demo(tmp_path / "new" / "demo")
    assert "Wrote 2 guides, 7 notebooks and 3 example tables" in capsys.readouterr().out
    assert sorted(p.name for p in folder.iterdir()) == ["01_first_look.ipynb", "02_your_own_table.ipynb", "03_more_tools.ipynb", "04_emergency_department.ipynb", "05_change_and_targets.ipynb", "06_waiting_lists.ipynb", "07_theatre_sessions.ipynb", "GUIDE.md", "START_HERE.md", "data"]
    stays = pd.read_csv(folder / "data" / "stays.csv")
    attendances = pd.read_csv(folder / "data" / "attendances.csv")
    assert ht.occupancy(stays, start="admitted", end="discharged", period_start="2025-01-01").ok
    assert len(attendances) > 1000 and stays["discharged"].isna().any()  # patients still in hospital are kept
    department = pd.read_csv(folder / "data" / "department.csv")
    assert list(department.columns) == ["attendance_id", "arrived", "seen", "departed", "stream"]  # nothing a real table would not have
    assert ht.ed(department, group="stream", seen="seen", staff=[2] * 8 + [4] * 4 + [5] * 8 + [4] * 4, refits=0, weeks=6).ok
    assert "## Questions it answers" in (folder / "START_HERE.md").read_text()
    assert "## beds" in (folder / "GUIDE.md").read_text()


def test_demo_never_overwrites(tmp_path):
    folder = ht.demo(tmp_path / "demo")
    mine = folder / "02_your_own_table.ipynb"
    mine.write_text("my own work")
    with pytest.raises(FileExistsError, match="Nothing was written"):
        ht.demo(folder)
    assert mine.read_text() == "my own work"
    (tmp_path / "a-file").write_text("x")
    with pytest.raises(FileExistsError, match="is a file"):
        ht.demo(tmp_path / "a-file")
    other = tmp_path / "has-other-things"
    other.mkdir()
    (other / "notes.txt").write_text("keep me")
    ht.demo(other)  # a folder with unrelated files in it is fine
    assert (other / "notes.txt").read_text() == "keep me" and (other / "01_first_look.ipynb").exists()


def test_the_command_line(tmp_path, capsys):
    assert main([]) == 0 and "Questions it answers" in capsys.readouterr().out
    assert main(["beds"]) == 0 and capsys.readouterr().out.startswith("## beds")
    assert main(["bedz"]) == 2 and main(["a", "b", "c"]) == 2
    capsys.readouterr()
    assert main(["demo", str(tmp_path / "d")]) == 0 and (tmp_path / "d" / "START_HERE.md").exists()
    assert main(["demo", str(tmp_path / "d")]) == 1 and "Nothing was written" in capsys.readouterr().err
    ran = subprocess.run([sys.executable, "-m", "hospitools"], capture_output=True, text=True)
    assert ran.returncode == 0 and "ht.demo(" in ran.stdout


def test_a_failed_check_says_where_to_look():
    result = ht.queue(arrivals=10, service=1, servers=8)
    assert ".diagnostics()" in repr(result)
    assert ".diagnostics()" not in repr(ht.queue(arrivals=1, service=1, servers=8))
