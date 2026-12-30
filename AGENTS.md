# AGENTS.md — `deck-mic-pipeline`

All work in this repository **must** follow [`obra/superpowers` `subagent-driven-development`](https://github.com/obra/superpowers/blob/main/skills/subagent-driven-development/SKILL.md).

## Mandatory Workflow

1. **Isolated branch / worktree:** Never implement directly on `main` without explicit user consent. Work on a dedicated feature branch or git worktree.
2. **Plan & progress ledger:** For multi-task work, maintain a ledger under git-ignored `.superpowers/sdd/<plan>/progress.md` (`# SDD ledger — plan: <path>`). Record `BASE`, `HEAD`, task completion lines, and every decision as `Ruling: <what> — <why> — <cost if wrong>`. Trust the ledger and `git log` over memory after compaction.
3. **Fresh implementer subagent per task:** Dispatch one isolated subagent per task with a concise brief file (one task, exact requirements, interfaces, report path — never pasted session history). Record `BASE` (`git rev-parse HEAD`) before dispatch. Do **not** run conflicting implementation subagents in parallel.
   - **No-subagents contract:** Implementers never spawn helper subagents or self-reviewers. Review comes from the controller after the report.
   - **Explicit model selection:** Always specify the model tier explicitly on every dispatch (cheap/mid for mechanical 1–2 file specs, standard for multi-file integration, most capable for architecture and final whole-branch review).
4. **Mandatory task review gate (never skip):** After each task reports `DONE`, generate a diff package over `BASE..HEAD` (never `HEAD~1`) and dispatch a separate task reviewer subagent with the brief, report, diff file, and binding constraints. Do not pre-judge findings or ask reviewers to re-run already-passed tests. Require **both** verdicts before advancing:
   - Spec compliance
   - Task / code quality
   Fix every Critical/Important finding or spec gap in a fix loop ending with a scoped re-review (never silent discards, never controller quick-fixes).
5. **Final whole-branch review:** Once all tasks are complete, run a broad final review on the most capable available model before merging or finishing.
6. **Continuous execution & stop rules:** Do not pause to ask "should I continue?" between tasks. Stop only for: (a) irreversible/destructive operations, (b) security-sensitive actions, (c) external side effects (push to shared branch, merge, publish) where consent isn't already given, or (d) a plan so broken every path forward is a guess.

## Repository Guardrails

- **No datasets, models, or secrets in git:** Never commit `.wav`, `.onnx`, `.pt`, checkpoints, tokens, or API keys.
- **Training/runtime parity:** Any feature-extraction change in `training/src/deck_wake_train/features.py` (DC removal, RMS norm floor, filterbank) must match `runtime/deck-wake-dualmic` identically and pass parity tests.
- **Verification:** Run `cargo test --workspace` for Rust crates and `unittest`/`pytest` under `training/tests/` for Python changes.
