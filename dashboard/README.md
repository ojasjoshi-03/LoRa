# FedAlign Research Studio

The Command Center and six companion sections read local approved experiment evidence. The graphite and amber shell includes persisted light and dark themes, research and presentation modes, and a collapsible sidebar. Presentation mode has a guided walkthrough with Alt+Left and Alt+Right. Recorded mode uses bundled fonts and assets.

## Structure

| Path | Responsibility |
| --- | --- |
| `api/main.py`, `api/evidence.py` | Local FastAPI endpoints, typed evidence, discovery, comparison and download projections |
| `src/branding.ts`, `src/main.tsx` | Brand, navigation, route and preference state |
| `src/sections.tsx`, `src/components.tsx` | Seven modular views and reusable research displays |
| `src/federation.tsx`, `src/alignment.tsx`, `src/workbenches.tsx`, `src/workflows.tsx` | Interactive graph, evaluation views, mechanism forms, replay and evidence inspection |
| `api/mechanisms.py`, `api/compression_worker.py`, `src/services.ts` | Bounded mechanism endpoints, isolated CPU codec worker and service contracts |
| `src/contracts.ts`, `src/style.css` | Frontend contracts and design tokens |
| `tests/`, `screenshots/` | Evidence and browser checks, actual screenshots |

## Run locally

Use the existing Python 3.11 environment if it already has the pinned packages. For a separate environment, run the following from `dashboard`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
npm.cmd ci
```

Production uses the same local origin for the UI and API.

```powershell
npm.cmd run build
.\start.ps1
```

Open `http://127.0.0.1:8765/`. For development, keep the API running and use `npm.cmd run dev` in a second terminal. Vite serves `http://127.0.0.1:5173/` and proxies `/api` to port 8765. Initial dependency installation requires package access or a populated local cache. Recorded operation after installation and build is offline.

## Evidence and API

The default root is repository-local `member2_llm`. An isolated test root may be set via `FEDALIGN_EVIDENCE_ROOT`. Discovery reads the known filenames under `outputs/cloud/m7_integrated/`, including the failed attempt's `run/` directory. Approved profile metadata connects to `outputs/adapters/m7_cloud_*/`, where headers and PEFT configuration are inspected. `outputs/metrics/m7_integrated_backend_comparison.json` is cross-checked against the event ledger and measured payloads. `results/M7_4B_PRIVACY_READINESS_RESULTS.md` supplies the controlled privacy fixture observations. Raw evidence stays byte-identical. Execution-time live events are classified as recorded when displayed.

| GET route | Response |
| --- | --- |
| `/api/health`, `/api/overview` | Readiness, validation issues, derived counts and view data |
| `/api/experiments`, `/api/experiments/{id}` | Discovered runs and run detail |
| `/api/experiments/{id}/events`, `/api/experiments/{id}/model` | Projected event ledger and adapter metadata |
| `/api/comparison`, `/api/capabilities` | Matched transport evidence and available or deferred capabilities |
| `/api/resources` | Logical CPU count and current system RAM. GPU utilization is unavailable |
| `/api/experiments/{id}/artifacts`, `/api/experiments/{id}/artifacts/{artifact}` | Allowlisted metadata and validated JSON downloads with source paths |

Downloads are approved projections. Private diagnostics, weights, arbitrary paths, raw training records and individual updates have no route. Optional measurements stay null. A contradictory comparison or run raises a visible validation issue. Comparisons use matching run configurations and recorded model, reference and token-plan identities. Graphical widths are proportional to measured bytes.

The mechanism workbenches accept synthetic inputs and call the existing implementation. CPU compression uses the existing ML environment only when submitted. It is limited to one worker and checks available memory. Clipping, noise and masking use local pinned Member 3 source and NumPy. The Gaussian calculator reports conditional ideal accounting. Experiment Studio connects to the guarded job controller for synthetic and actual-model CPU profiles. [Execution endpoints and safeguards](M7-5-INTEGRATION.md)

Run `python -B -m unittest discover -s tests -v` for evidence and mechanism verification. With the production server running, run `npm.cmd run test:browser`. Set `FEDALIGN_CHROME` if Chrome is installed outside the default Windows path. Browser fixture overrides leave approved evidence unchanged. The M7-3B captures are in `screenshots/m7-3b/`.

`node tests/execution-browser.mjs` checks a blocked local TinyLlama preflight, a cancelled synthetic run, and one completed synthetic job when host RAM passes preflight. Its generated run directories are isolated from imported evidence. The captures are in `screenshots/m7-5/`.

The Playground serves archived M6-A responses and the approved M8 24-token and 96-token Colab comparisons. It defaults to the 96-token notebook example. The Evidence Vault exposes the two validated inference exports separately from training. [M8-B1 implementation and verification](M8-B1-IMPLEMENTATION.md)

## Final acceptance and demonstration

The frozen dashboard serves verified M7 evaluations and both M8 inference exports from local evidence. The guarded runner supports lightweight synthetic jobs without loading model weights. Browser acceptance denied external requests while retaining localhost. Local live inference and actual-model dashboard training remain outside the verified scope, and numerical masking does not establish cryptographic secure aggregation. [System acceptance](M8_FINAL_SYSTEM_ACCEPTANCE.md) · [Faculty demonstration and restart guide](DEMO_GUIDE.md)
