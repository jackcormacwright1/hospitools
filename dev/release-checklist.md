# Release checklist

1. `main` is green in CI.
2. Every example in the README runs.
3. Version bumped in two places: `pyproject.toml` and `src/hospitools/__init__.py`.
4. Changelog has an entry for the version.
5. Status line and classifier updated if the stage has changed (pre-alpha, alpha, beta).
6. Build fresh and check:

   ```
   rm -rf dist
   python -m build
   python -m twine check dist/*
   ```

7. Install the wheel in a clean environment and run the README quick start.
8. Upload: `python -m twine upload dist/*` (username `__token__`; the token stays out of the repository and out of chat).
9. Tag and push: `git tag v0.1.0` then `git push origin v0.1.0`.
10. Create the GitHub release from the tag, with the changelog entry as its notes.
11. Bump `main` to the next development version (`0.2.0.dev0`).
