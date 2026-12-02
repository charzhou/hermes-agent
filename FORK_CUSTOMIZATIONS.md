# Hermes fork maintenance

This file records the intentional differences that must be reviewed when
bringing `upstream/main` into this fork. It is a maintenance index, not a
second source of truth for runtime behavior.

## Current ownership groups

| Fork-owned area | Main entry points | Sync rule |
| --- | --- | --- |
| Context floor policy | `agent/context_policy.py`, callers in `agent/`, `tools/schemas.py`, `tools/deferral.py`, `tools/calls.py`, and `hermes_cli/` | Keep the 32K opt-in policy separate from upstream model metadata. If upstream adds an equivalent policy, compare behavior and remove the duplicate fork layer. |
| Feishu delivery metadata seam | `gateway/platforms/delivery_metadata.py`, callers in `gateway/platforms/base.py`, `gateway/run_turn.py`, `gateway/turn_context.py` | Upstream moved Feishu out of core to `plugin-catalog/feishu.yaml` (and removed `plugins/platforms/feishu/`). Keep the core `delivery_metadata` plumbing intact until fork Feishu customizations are ported to a standalone plugin. |
| TUI/source integration | TUI gateway and desktop/TUI session source propagation | Preserve explicit session source/platform identity. Validate with the TUI gateway tests after any gateway session refactor. |
| Notification admission | `gateway/session_automation.py`, `persistence/authority/admissions.py`, `persistence/sqlite/authority/admissions.py` | Keep admission database waits off the gateway loop and revalidate the route after each wait. Use upstream's committed-source and delegate-parent ownership rules, including detached conversations and receipt retries; test resets, thread metadata changes, and relay provenance. |
| OpenAI image compatibility | `plugins/image_gen/openai/__init__.py` and its focused tests | Use upstream's endpoint resolver for custom base URLs, named providers, and profile-scoped credentials. The earlier unused fork resolver has been removed. |
| Fork Docker dependency closure | `Dockerfile`, `docker/stage2-hook.sh`, `.github/workflows/docker-publish-fork.yml` | Fork images build every Linux-container-compatible optional extra into the sealed venv, test each native architecture, and publish the exact tested image bytes. The image provenance marker makes the baked environment authoritative, so stage2 skips PM generation refresh and first-boot installs. A commit tag (`sha-<commit>`) is always published; `prod` and `latest` advance only from a `prod` push. The cross-architecture KittenTTS/Torch CUDA closure remains excluded because its arm64 wheel set fails PM validation. Keep the official image's curated default unchanged. |
| Fork packaging/CI | Fork-owned Docker/workflow files | Keep deployment changes fork-specific unless upstream adopts the same workflow. |

## Upstream sync procedure

1. Fetch both remotes and record the merge base and the two branch tips.
2. Review the incoming merge with `git diff --stat` and `git diff --name-status`.
3. Search for each fork-owned symbol and path in the incoming tree. If upstream
   now provides the same behavior, delete the fork duplicate instead of adding
   another compatibility layer.
4. Resolve conflicts by ownership group. Do not change upstream runtime code
   merely to satisfy a fork-only test.
5. Run focused tests for every touched group, then `git diff --check` and the
   applicable `scripts/run_tests.sh` suite.
6. Before publishing, verify that the fork tip contains the intended merge and
   that the remote branch and peeled tags point at the expected commits.

Useful review commands:

```bash
git fetch upstream main
git diff --stat main...upstream/main
git diff --name-status main...upstream/main
git diff upstream/main..main
git log --oneline --decorate --graph --max-count=30 main upstream/main
```

The authoritative fork behavior remains in code and tests; update this index
when a customization is added, removed, or absorbed upstream.

The payload manifest resolver now handles Docker's in-place `repo: "."` layout
upstream. Keep that shared resolver; the fork's sealed-environment selection still
prevents an old writable generation from hiding bundled dependencies.

Explicit plugin builds pass the managed environment's target Python and selected
extras into upstream's workspace generator. The shared generator omits plugin
development groups from the temporary runtime snapshot while preserving selected
runtime dependencies and the catalog-pinned source.
