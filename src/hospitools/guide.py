"""Finding your way in: ``hospitools.help()`` and ``hospitools.demo()``."""

from __future__ import annotations

from pathlib import Path

REPOSITORY = "https://github.com/jackcormacwright1/hospitools"
ISSUES = REPOSITORY + "/issues"

_TOOLS = [
    ("occupancy", "How full were we? Beds occupied over time, and against the beds there are."),
    ("forecast", "What is coming? Forecasts any series by hour, day or week, and says how far to trust it."),
    ("beds", "How many beds do we need, and what would change that? Simulates admissions and stays."),
    ("compare", "Is this group different from that one, and by how much?"),
    ("spc", "Has anything really changed? A control chart that tells change from ordinary variation."),
    ("event_times", "How long does it take, counting the ones that have not finished yet?"),
    ("queue", "What does queueing theory say about waits and the servers needed?"),
    ("ed", "What does time in the emergency department look like under this demand and this staffing?"),
    ("impact", "Did the change work? What happened after a date, against what would have been expected."),
    ("trajectory", "Will we hit the target by the date, and what would it take?"),
    ("data_quality", "Is this table fit to use? Every fault the tools look for, in one report."),
    ("waiting_list", "Where will the waiting list be, who will have waited too long, and what activity reaches a target?"),
    ("waiting_list_counts", "The same, from weekly counts and a snapshot of the list."),
    ("sessions", "How many theatre sessions does the activity need, how likely are they to overrun, and which mixes of cases use the time best?"),
]



def _read(name: str) -> str:
    from importlib import resources

    return resources.files("hospitools").joinpath("tutorials", name).read_text(encoding="utf-8")


def help(topic: str | None = None) -> None:  # noqa: A001 - the name a user will try first
    """Print what the package is for and what it needs, or more about one part of it.

    Parameters
    ----------
    topic
        Leave out for the one-minute version: the questions it answers, the
        table you need to bring, and when it will not work. ``"guide"`` for
        every tool in detail. A tool's name, such as ``"beds"``, for that
        tool alone.

    Examples
    --------
    >>> import hospitools as ht
    >>> ht.help()  # doctest: +ELLIPSIS
    hospitools ...
    >>> ht.help("queue")  # doctest: +ELLIPSIS
    ## queue
    ...
    """
    import hospitools

    names = [name for name, _ in _TOOLS]
    if topic is None:
        print(f"hospitools {hospitools.__version__}\n")
        print(_read("START_HERE.md").split("\n", 1)[1].strip())
        print(f"\nSource and documentation   {REPOSITORY}\nReport a problem           {ISSUES}")
        return
    if topic == "guide":
        print(_read("GUIDE.md").strip())
        return
    if topic not in names:
        raise ValueError(f"no help on {topic!r}. Use help() for the short version, help('guide') for all of it, or one of {names}")
    sections = ("\n" + _read("GUIDE.md")).split("\n## ")
    shared, own = sections[1], next(section for section in sections if section.startswith(topic + "\n"))
    print("## " + own.strip())
    print("\n## " + shared.strip())
    print(f"\nEvery argument: help(hospitools.{topic})")


def demo(path="hospitools-demo") -> Path:
    """Write the tutorial notebooks and some example data into a folder, ready to open.

    Parameters
    ----------
    path
        The folder to write into. It is created if it is not there. Nothing
        that already exists is ever overwritten: if any of the files is there
        already, nothing is written and the call says which.

    Returns
    -------
    pathlib.Path
        The folder.

    The example data are made up by ``hospitools.synthetic.make_hospital`` and
    ``make_ed``: no real patient is in them. The hospital's tables cover one
    year from 2025-01-01, taken at 2026-01-01; the emergency department's
    covers twelve weeks from 2025-04-07.

    Examples
    --------
    >>> import hospitools as ht, tempfile
    >>> folder = ht.demo(tempfile.mkdtemp() + "/demo")  # doctest: +ELLIPSIS
    Wrote ...
    >>> sorted(p.name for p in folder.iterdir())
    ['01_first_look.ipynb', '02_your_own_table.ipynb', '03_more_tools.ipynb', '04_emergency_department.ipynb', '05_change_and_targets.ipynb', '06_waiting_lists.ipynb', '07_theatre_sessions.ipynb', 'GUIDE.md', 'START_HERE.md', 'data']
    """
    from importlib import resources

    import hospitools

    folder = Path(path).expanduser()
    if folder.exists() and not folder.is_dir():
        raise FileExistsError(f"{folder} is a file, not a folder")
    notebooks = sorted(p for p in resources.files("hospitools").joinpath("tutorials").iterdir() if p.name.endswith(".ipynb"))
    if not notebooks:
        raise FileNotFoundError(f"the tutorials are missing from this install of hospitools. They are also at {REPOSITORY}")
    guides = ["START_HERE.md", "GUIDE.md"]
    names = guides + [p.name for p in notebooks] + ["data/stays.csv", "data/attendances.csv", "data/department.csv"]
    there = [name for name in names if (folder / name).exists()]
    if there:
        raise FileExistsError(
            f"{folder} already holds {', '.join(there)}. Nothing was written, so that your own work is not replaced: "
            "choose another folder"
        )
    (folder / "data").mkdir(parents=True, exist_ok=True)
    for notebook in notebooks:
        (folder / notebook.name).write_bytes(notebook.read_bytes())
    for guide in guides:
        (folder / guide).write_text(_read(guide), encoding="utf-8")
    hospital = hospitools.synthetic.make_hospital(seed=1, days=365, scale=0.5, start="2025-01-01")
    hospital.spells.to_csv(folder / "data" / "stays.csv", index=False)
    hospital.ed_attendances.to_csv(folder / "data" / "attendances.csv", index=False)
    department = hospitools.synthetic.make_ed(seed=1, days=84, scale=0.5)
    department.attendances.to_csv(folder / "data" / "department.csv", index=False)
    print(f"Wrote 2 guides, {len(notebooks)} notebooks and 3 example tables to {folder.resolve()}")
    print("Read START_HERE.md (one minute), then open 01_first_look.ipynb.")
    print('The notebooks need charts and Jupyter: pip install "hospitools[plot]" jupyter')
    return folder
