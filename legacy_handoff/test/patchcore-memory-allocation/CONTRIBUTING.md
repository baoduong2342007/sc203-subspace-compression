# Contributing

Use English for code, issues, documentation and commit messages. Keep personal names as supplied by the team.

1. Open a bounded issue with owner, expected output, dependencies and acceptance criteria.
2. Work on a named branch, keeping unrelated changes separate.
3. Run the relevant checks; the full core checks are below.
4. Explain any change to features, splitting, budgets, selection or evaluation in the PR.
5. Obtain one teammate's review before merging to `main`.

```bash
python -m ruff check .
python -m unittest discover -s tests -v
python -m patchcore_budget demo --out artifacts/my-change-demo
python -m build
```

Do not commit datasets, feature caches, downloaded weights, access tokens or large model artifacts. Commit small result tables only with provenance and a clear synthetic/pilot/final status.

Research changes must update the protocol and implementation status. Never tune a final selector against test labels. Record exploratory changes and the runs they invalidate. Preserve incomplete/failed runs instead of editing their logs to look complete.

There is no need to add tests that merely repeat a trivial implementation. Numerical behavior, leakage boundaries, storage and evaluation changes need independent checks.
