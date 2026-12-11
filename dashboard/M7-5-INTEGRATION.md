# M7-5 execution integration

The current service connects the five bounded mechanism operations in the table below. All mechanism outputs come from the existing project implementations. Recorded evidence and local host inspection remain read-only.

| Endpoint | Input → output | Current implementation and component |
| --- | --- | --- |
| GET `/api/mechanisms/capabilities` | No input → booleans per operation | Local runtime discovery in the workbenches |
| POST `/api/mechanisms/compression` | `CompressionInput` → `CompressionResult` | Existing adaptive LoRA policy, pruning and serializers. Compression Laboratory |
| POST `/api/mechanisms/clipping` | `Clip` → `ClipResult` | Hash-verified Member 3 clipping. Privacy Laboratory |
| POST `/api/mechanisms/noise` | `Noise` → `NoiseResult` | Hash-verified Member 3 Gaussian draw. Privacy Laboratory |
| POST `/api/mechanisms/masking` | `Mask` → `MaskResult` | Hash-verified Member 3 numerical masking. Privacy Laboratory |
| POST `/api/mechanisms/accounting` | `Accounting` → `AccountingResult` | Existing ideal Gaussian accountant. Privacy Laboratory |

Request bounds and response models are defined in `api/mechanisms.py` and mirrored in `src/services.ts`. The compression worker requires the existing project Python environment and a free CPU-worker slot. Member 3 operations require local pinned source and NumPy. Bounded inputs are synthetic and the accountant reports conditional ideal values.

## Execution routes

The local controller owns a single execution slot. Each preflight token expires after two minutes, applies to one exact configuration and can be consumed once. Launch recomputes the checks before starting a worker.

| Endpoint | Request → response | Backend and validations | UI and remaining blocker |
| --- | --- | --- | --- |
| GET `/api/execution/profiles` | No input → profiles, editable bounds and current preflight readiness | Two synthetic Flower transports and four immutable pinned SFT/DPO CPU profiles |
| POST `/api/execution/preflight` | Profile and configuration → checks and optional launch token | Validates bounded settings, pins, assets, disk, RAM and job locks. Inspection is CPU-only. |
| POST `/api/execution/jobs` | Exact request, token and actual-model confirmation → job | Runs the fixed worker. Actual-model mode delegates to the unified runner and its resource gate. |
| GET `/api/execution/jobs`, GET `/api/execution/jobs/{id}` | Public job history or one job | Returns sanitized process lifecycle metadata. |
| POST `/api/execution/jobs/{id}/cancel` | Job ID → job | Requests termination of the owned process tree. The controller reports cancellation after the worker exits. |
| GET `/api/execution/jobs/{id}/telemetry` | Job ID → validated event ledger | Bounded polling projects events from the runner with finite metrics and source validation. |
| GET `/api/execution/jobs/{id}/evidence` | Job ID → approved run and artifacts | Registers only completed, matching worker evidence. The dashboard refreshes all recorded views. |

Generated files live under `member2_llm/outputs/dashboard_execution/`, outside the imported historical archive. Failed and cancelled jobs remain in the job registry. The API does not expose worker internals or raw logs. After a restart the controller marks interrupted jobs failed and attempts to stop previously owned live workers using the persisted process identity. It does not resume training.

Synthetic runs use the existing simulation and report real round events and measured transport bytes. They have no optimizer steps or model-loss observations. Actual-model settings remain fixed by the verified profiles. GPU readiness is unavailable for these CPU profiles. DP and masking are disabled for execution. The M8 acceptance review remains separate.
