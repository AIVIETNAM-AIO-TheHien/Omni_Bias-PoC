# Execution plans

Use a plan for complex, risky or multi-session tasks. Store it in `plans/active/` and link it from [STATUS](STATUS.md). Move it to `plans/completed/` only after acceptance checks are met, or record cancellation explicitly.

## Plan format

- Objective and scope / non-goals
- Dependencies and affected files
- Acceptance criteria and validation commands
- Implementation checklist
- Progress and evidence
- Decisions and blockers
- Final results and remaining limitations

Update the plan at meaningful checkpoints. Keep it resumable and self-contained enough for a new agent to continue. Do not invent results.
