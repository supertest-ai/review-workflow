---
name: local-review-loop
description: Converge code changes locally with standalone review-workflow before pushing and posting once to a PR, including declines, approval verification, and exit 15 manual recovery.
---

# Local Review Loop

Converge on a feature branch before pushing. Keep `.review/` gitignored and the working tree free of unstaged tracked edits.

## Loop

1. **Run branch-mode review** (omit `--pr`; writes `.review/run` and the ledger in `review-workflow/runs/` under the clone's git directory):
   ```bash
   review-workflow local run
   ```
   - The run takes the first usable rung of the model ladder, an ordered list of `driver:model[:effort]` rungs (`~/.config/review-workflow/config.toml`, else Claude first). `--driver claude|codex|antigravity` or `REVIEW_DRIVER` keeps only that driver's rungs.
   - Triage narrows specialists by default; pass `--no-triage` for all specialists.

2. **Branch on exit code:**
   - **Exit `0`:** review ran (`approve` and `changes-requested` both exit `0`). Read `.review/run/local-summary.md`.
   - **Exit `15` (quota exhausted):** the CLI already exhausted every usable rung on the model ladder; do not rerun. Follow the printed `--driver manual` recipe: read each listed prompt, write its JSON result in-session, then run `review-workflow local finalize --packet-dir .review/run`.
   - **Other non-zero (`11`/`12`/`13`):** read `.review/run/local-validation.json`, fix the tooling issue, and rerun once. Escalate after two failures on the same reviewer; never hand-edit artifacts.

3. **Branch on verdict:**
   - **`changes-requested`:** fix blocking findings as a class (not just the cited line), or record accepted ones on the current packet:
     ```bash
     review-workflow local decline --packet-dir .review/run --finding <id> --reason "<why>"
     ```
     Stage or commit locally and return to step 1 (subsequent runs diff only the delta). Do not push or run `local post` mid-loop.
   - **`approve`:** done. Non-blocking findings do not block publication; if you polish, return to step 1.

## Publish and Verify Once

1. **Commit if staged** (run formatters before the final review so `HEAD^{tree} == review_tree_sha`), then push once and open/update the PR.
2. **Post once** (batches inline findings into one PR review without re-reviewing):
   ```bash
   review-workflow local post --pr <number>
   ```
3. **Verify local approval / gate evidence:**
   ```bash
   review-workflow local check-approval --pr <number>
   ```
   (Or run the repo's gate-evidence task wrapping `local check-approval`.)
