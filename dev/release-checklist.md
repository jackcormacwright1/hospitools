# Release checklist

1. `main` is green in CI.
2. Every example in the README runs.
3. No argument was added anywhere but the end of a tool's arguments (a test checks this), and nothing a patch release changes in results goes unmentioned in the changelog.
4. Version bumped in two places: `pyproject.toml` and `src/hospitools/__init__.py`.
5. Changelog has an entry for the version.
6. Status line and classifier updated if the stage has changed (pre-alpha, alpha, beta).
7. Build fresh and check:

   ```
   rm -rf dist
   python -m build
   python -m twine check dist/*
   ```

8. Install the wheel in a clean environment and run the README quick start.
9. Upload: `python -m twine upload dist/*` (username `__token__`; the token stays out of the repository and out of chat).
10. Tag and push: `git tag v0.1.0` then `git push origin v0.1.0`.
11. Create the GitHub release from the tag, with the changelog entry as its notes.
12. Bump `main` to the next development version (`0.2.0.dev0`).
