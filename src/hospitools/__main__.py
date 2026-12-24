"""``python -m hospitools`` prints the guide; ``python -m hospitools demo FOLDER`` writes the tutorials."""

import sys

from hospitools.guide import demo, help


def main(arguments=None) -> int:
    arguments = sys.argv[1:] if arguments is None else list(arguments)
    if arguments[:1] == ["demo"] and len(arguments) <= 2:
        try:
            demo(*arguments[1:])
        except (FileExistsError, FileNotFoundError) as problem:
            print(problem, file=sys.stderr)
            return 1
        return 0
    if len(arguments) > 1:
        print(
            "usage: python -m hospitools              what it is for and what it needs\n"
            "       python -m hospitools guide        every tool in detail\n"
            "       python -m hospitools beds         one tool\n"
            "       python -m hospitools demo FOLDER  write the guides, tutorial notebooks and example data",
            file=sys.stderr,
        )
        return 2
    try:
        help(*arguments)
    except ValueError as problem:
        print(problem, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
