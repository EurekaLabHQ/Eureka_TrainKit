# Contributing

Thanks for contributing to Eureka TrainKit. By contributing you agree that
your contributions are licensed under the [MIT License](LICENSE).

## Development setup

```bash
# Python 3.10+ and Node.js 20+ required
git clone <repo-url>
cd Eureka_TrainKit

# Option A: bootstrap script (Git Bash / Linux / macOS)
bash scripts/bootstrap.sh

# Option B: manual
python -m venv .venv
. .venv/Scripts/activate        # Windows
# . .venv/bin/activate          # Linux/macOS
pip install -e ".[dev]"

cd apps/web && npm ci && cd ../..
```

## Workflow

1. Create a branch from `main`.
2. Make small, reviewable changes. One concern per commit/PR.
3. Write tests alongside implementation (unit for logic, integration for
   storage/manager wiring, e2e for CLI).
4. Run all checks before pushing:

   ```bash
   ruff check .
   ruff format --check .
   pytest

   cd apps/web
   npm run lint
   npm run typecheck
   npm run format:check
   npm run build
   cd ../..
   ```

5. Open a PR against `main`. CI runs the same checks on Ubuntu.

## Code standards

- **Python**: type hints on all public functions, docstrings on modules and
  public classes, formatted by Ruff (`line-length = 100`).
- **TypeScript**: strict mode, formatted by Prettier, linted by ESLint.
- **Validation**: all external configuration inputs are validated with
  Pydantic models in `trainkit.core.config` — never deep in pipelines.
- **Errors**: fail loudly with clear messages; never silently swallow
  exceptions or modify original datasets.
- **Docs**: update `ARCHITECTURE.md` / `SPECIFICATION.md` when module
  responsibilities or contracts change.

## Commit messages

Use concise imperative subjects, e.g.:

```
Add CSV dataset adapter
Fix SQLite run metrics serialization
```

## Reporting issues

Include: Python/Node versions, OS, the config or command that triggered the
issue, and the full traceback. For hardware issues, state the exact
hardware/driver — compatibility is only claimed when tested.

## Community scope and conduct

Participants must follow [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

Sandcovery live execution, paid/provider routing, and the next-phase roadmap are
maintainer-led. Community issues and PRs are welcome for reproducible local
bugs, tests, documentation, and improvements tied to current
[KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) entries.

`TEST_REPORT.md` and `RELEASE_CHECKLIST.md` are dated audit snapshots, not
current release approval. Before filing or reviewing an issue, check the latest
CI run and current code so contributors do not report already-fixed behavior.
