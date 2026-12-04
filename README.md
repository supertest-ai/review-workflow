# review-workflow

Repo-owned kernel for agent code review: packet layout, specialist triage,
structured finding validation, Risk profile rendering, and PR review gating.

## Quick start

Run directly from GitHub with `uvx`:

```bash
uvx --from git+https://github.com/supertest-ai/review-workflow.git review-workflow --help
```

Run a local review against the current branch or pull request:

```bash
uvx --from git+https://github.com/supertest-ai/review-workflow.git   review-workflow scripted local-review --pr <number>
```

Post the validated summary and Risk profile to the pull request:

```bash
uvx --from git+https://github.com/supertest-ai/review-workflow.git   review-workflow local post --packet-dir <packet-dir> --pr <number>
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
