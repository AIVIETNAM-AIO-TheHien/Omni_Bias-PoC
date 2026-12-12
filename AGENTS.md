# Working in this repository

## Workflow

1. **Orient.** At the repository root, check `git status --short --branch` and `git rev-parse --short HEAD`. Check the remote before remote operations. Preserve existing edits. Read [README](README.md), [STATUS](docs/STATUS.md), and the relevant active plan. Reconcile documented progress with actual evidence.
2. **Explore.** Use [ARCHITECTURE](docs/ARCHITECTURE.md) to locate relevant entry points, implementations, dependencies, tests and evidence. Expand exploration only as needed. Consult [ROADMAP](docs/ROADMAP.md), [DECISIONS](docs/DECISIONS.md) and [METHODOLOGY](docs/METHODOLOGY.md) for research changes.
3. **Plan.** Proceed directly for trivial tasks. For non-trivial work, state scope, risks and observable acceptance criteria. Follow [PLANS](docs/PLANS.md) for complex or resumable tasks. Coordinate ownership of files when collaborating.
4. **Implement.** Reuse existing modules and keep changes focused. If delegating to a coding agent, use the existing project workspace, verify its branch, and communicate the task and acceptance checks. Report unavailable tools; do not silently switch agents when one was explicitly requested.
5. **Verify.** Review the diff, run relevant tests and exercise affected entry points. After pipeline changes, use a small real-data smoke test before bulk execution when data and compute are available. Report skipped or unavailable checks separately from successful checks.
6. **Document and hand off.** Update the document that owns the changed fact. Report revision, changes, checks and outcomes, evidence, blockers and next action. Commit, push or submit only as authorized.

## Research guardrails

- Never fabricate data, citations, metrics or execution results.
- Preserve raw datasets, original sample IDs, split membership and historical artifacts. Prevent evaluation leakage.
- Record dataset/model versions, configuration, seed where applicable, evaluation protocol and artifact paths. Distinguish simulated, pilot and full results.
- Do not silently change approved research or evaluation protocols.
- Estimate costs and obtain approval before paid API calls, substantial compute, large downloads or destructive operations.
- Keep credentials, downloaded data and model weights out of Git.

## Continuous improvement

For recurring failures, investigate the cause and prefer testable safeguards over repeated reminders. Record durable findings in the owning document. Propose changes to project-wide rules or research protocols for approval. Verify improvements against the original failure. Do not expand scope merely to improve the template.

## Document ownership

- README: project overview and run commands.
- STATUS: current progress, evidence, active plans and next action.
- ROADMAP: goals, phases and exit criteria.
- ARCHITECTURE: implemented structure and entry points.
- DECISIONS: approved or proposed decisions and rationale.
- METHODOLOGY: dataset, experiment and evaluation protocols.
- PLANS: planning convention; individual plans track execution.

Update only affected documents. Update this file only for approved workflow or routing changes.
