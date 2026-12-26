# Dependency Hygiene — Active

**Quick filter:** `grep -n "— Active" README/Notes/dependency-hygiene-2026-12-26.md`

---

## Issue: Open Dependabot alerts across npm and pip manifests — Resolved

**First spotted:** 2026-12-26
**Resolved:** 2026-12-26
**Status:** Resolved

### Summary

All active dependency manifests were upgraded to patched versions and verified:
`kokoro.js` (77 alerts → 0), `kokoro.js/demo` (45 → 0), and `uv.lock` (75 → 0).
Two PyTorch constraints surfaced during the upgrade: `torch.jit.trace` is gone
in 2.16.0, so the project pins `torch>=2.13,<2.16` (2.15.0), and Python 3.10
was dropped (`requires-python = ">=3.11, <3.13"`) because the 3.10 resolver
branch forced an unpatched `transformers`.

The frozen experiment requirement files keep their original pins as provenance
(see "Accepted risk" below).

### Fix

**Files:**

- `kokoro.js/package.json`, `kokoro.js/package-lock.json` — `@huggingface/transformers` 4.3.2, `vitest` 5.1.2, `vite` 8.4.6, `rollup` 5.2.1, `typescript` 5.9.3, `prettier` 3.10.3.
- `kokoro.js/demo/package.json`, `kokoro.js/demo/package-lock.json` — `vite` 8.4.6, `@vitejs/plugin-react` 6.4.0, `eslint` 9.39.5, plus `overrides` for `@humanfs/node`, `brace-expansion`, `cross-spawn`, `flatted`, `semver`, `yaml` because ESLint 10 is not yet supported by `eslint-plugin-react`.
- `pyproject.toml` — `requires-python = ">=3.11, <3.13"`, `torch>=2.13,<2.16`, dev dependency group `pytest`.
- `uv.lock` — upgraded for Python 3.11–3.12 (torch 2.15.0, torchaudio 2.11.1, transformers 5.27.1, numpy 2.4.6 on 3.11 / 2.5.5 on 3.12).
- `.github/workflows/ci.yml` — re-enabled; added `kokoro-js` job running `npm ci && npm test`.

### Verification

```bash
uv sync && uv run pytest -q        # full suite
cd kokoro.js && npm ci && npm test && npm run build
cd kokoro.js/demo && npm ci && npm run lint && npm run build && npm audit
npm audit --omit=dev               # in kokoro.js and kokoro.js/demo: 0 vulnerabilities
bash scripts/check.sh
```

- `README/Notes/dependency-hygiene-2026-12-26.md` — this note.

### Executable Memory

- Regression test: `cd kokoro.js && npm ci && npm test`, `uv sync && uv run pytest -q`, `cd kokoro.js/demo && npm run lint && npm run build`, `bash scripts/check.sh`.

### Accepted risk

These files are frozen environment snapshots, kept verbatim as provenance:

- `requirements-export.txt` — CoreML export stack pinned to the last PyTorch
  tested with coremltools 8.3.0 (torch 2.5.0) and the transformers 4.44.2
  version that traces the duration model (see `debug-notes.md`, 2026-04-07).
  Consumers re-exporting models should use `uv sync` on Python 3.12 as
  `README.md` instructs.
- `scripts/lfm2_surgical/requirements-stage0.txt` and
  `requirements-hf-reference.txt` — frozen toolchains for the 2026-07-20 LFM2
  Stage-0 result.

Both stacks only load trusted local/HF checkpoints during maintainer-run
experiments; they are not shipped runtimes. Their Dependabot alerts are
dismissed as `tolerable_risk` with that reason. Re-pinning them requires
re-running the affected export/bakeoff measurements, not a lockfile edit.
