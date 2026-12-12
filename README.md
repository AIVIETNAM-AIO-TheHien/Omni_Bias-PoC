# AI Research Template

Reusable, agent-friendly starting point for research projects. This is a starter, not a completed research project.

## Initialize a new project

1. Rename this project and describe its objective, scope and owner here.
2. Fill in `docs/METHODOLOGY.md`, `docs/ROADMAP.md`, `docs/STATUS.md` and `docs/ARCHITECTURE.md` with known facts; use TBD where evidence is missing.
3. Record accepted and proposed decisions in `docs/DECISIONS.md`.
4. Select project dependencies, dataset access, compute and evaluation tools. Document actual setup and run commands here.
5. Open the repository root in your coding agent and ask it to follow `AGENTS.md`.

## Starter validation

With Python 3.11+ and pytest installed:

```sh
python -m pip install pytest
python -m pytest -q
```

The starter test checks Markdown links and required documents only. It does not validate any research implementation.
