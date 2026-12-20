# review-workflow

Repo-owned kernel for agent code review: packet layout, specialist triage,
structured finding validation, Risk profile rendering, and PR review gating.

## Quick start

Run directly from GitHub with `uvx`:

```bash
uvx --from git+https://github.com/supertest-ai/review-workflow.git review-workflow --help
```

Converge locally in branch mode (omit `--pr`, keep `.review/` gitignored),
then push and publish once (verifies `HEAD^{tree} == review_tree_sha` without re-reviewing):

```bash
RW="uvx --from git+https://github.com/supertest-ai/review-workflow.git review-workflow"
$RW local run                       # fix findings (or `local decline`) and rerun until approve
git commit -m "..." && git push     # commit if staged, push once
$RW local post --pr <number>        # post summary, batched inline review, and verdict once
$RW local check-approval --pr <number>
```

For the full agent workflow (driver flags, declines, exit `15` manual recovery), see
[`skills/local-review-loop/SKILL.md`](skills/local-review-loop/SKILL.md).

## Example `mise.toml`

Pin a commit SHA and wire standalone review tasks with zero shell wrappers:

```toml
[env]
REVIEW_WORKFLOW_REF = "<pinned-sha>"

[tasks.review]
run = 'uvx --from "git+https://github.com/supertest-ai/review-workflow.git@${REVIEW_WORKFLOW_REF}" review-workflow local run'

[tasks.review-post]
run = 'uvx --from "git+https://github.com/supertest-ai/review-workflow.git@${REVIEW_WORKFLOW_REF}" review-workflow local post'

[tasks.check-approval]
run = 'uvx --from "git+https://github.com/supertest-ai/review-workflow.git@${REVIEW_WORKFLOW_REF}" review-workflow local check-approval'
```

## Repository configuration

Add a `.review-workflow.toml` file at your repository root to customize routing,
prompts, and driver settings:

- `[local_convergence]` — specialist routing rules and escape hatches.
- `[prompts]` — repository-specific review rules, specialist overrides, and triage concerns.
- `[gh]` — set `require_wrapper = true` to require `scripts/gh.sh` instead of bare `gh`.
- `[claude]` — set `token_dir` to read `claude-oauth-token` for Claude reviewers.
- `[[command_specialists]]` — repo-owned review commands (`name`, `paths`, `command`). Each
  prints a `SpecialistAnswer` JSON object to stdout and gets `REVIEW_BASE_SHA`,
  `REVIEW_TREE_SHA`, `REVIEW_DIFF_PATH`, `REVIEW_PREFERRED`, `REVIEW_LIGHT_PREFERRED`, and
  `REVIEW_DECLINES_PATH`. That last file lists the author's earlier declines of this command's
  findings on the same PR or branch, for the command to read:
  `{"declines": [{"reviewed", "id", "file", "line", "priority", "title", "issue", "rationale"}]}`,
  where `reviewed` is the tree or head the decline answered. Listing a decline changes nothing
  about what blocks; only the command's own answer does.

## Development

```bash
uv sync --group dev
uv run pytest -q
```

## Contributing

This repository is bidirectionally synced with Supertest's monorepo. Open a pull
request against `main`; org members' PRs sync automatically, and external PRs
sync after a maintainer comments `/sync-upstream <40-char-head-sha>`.
