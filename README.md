# review-workflow

Repo-owned kernel for agent code review: packet layout, specialist triage,
structured finding validation, Risk profile rendering, and PR review gating.

## Quick start

Run directly from GitHub with `uvx`:

```bash
uvx --from git+https://github.com/supertest-ai/review-workflow.git review-workflow --help
```

Run a local review against the current branch or pull request (writes to `.review/run`
and records the run in `.reviews/review-workflow/runs/`):

```bash
uvx --from git+https://github.com/supertest-ai/review-workflow.git \
  review-workflow local run --pr <number>
```

Post the validated summary and Risk profile from `.review/run` to the pull request
(defaults to `--packet-dir .review/run` and `--head HEAD`):

```bash
uvx --from git+https://github.com/supertest-ai/review-workflow.git \
  review-workflow local post --pr <number>
```

Check whether an approving, untracked local review exists in any branch worktree ledger:

```bash
uvx --from git+https://github.com/supertest-ai/review-workflow.git \
  review-workflow local check-approval --pr <number>
```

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

## Development

```bash
uv sync --group dev
uv run pytest -q
```

## Contributing

This repository is bidirectionally synced with Supertest's monorepo. Open a pull
request against `main`; org members' PRs sync automatically, and external PRs
sync after a maintainer comments `/sync-upstream <40-char-head-sha>`.
