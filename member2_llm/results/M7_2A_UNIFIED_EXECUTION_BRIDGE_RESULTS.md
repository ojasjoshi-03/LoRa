# M7-2A unified experiment execution bridge

**Implementation PASS.** Verification covered injected fixtures, the real pinned Member 1 validators, and the M7-1 recorded replay. Real-model orchestration awaits M7-2B. No model weights were opened and no training ran.

## Execution entry point

From `member2_llm`, use the existing Python 3.11 virtual environment. These commands create a resolved-profile input and validate it without starting a run.

```powershell
.\venv\Scripts\python.exe -B -c "import json; from pathlib import Path; from experiments.m7_config import profile; Path('m7-sft.json').write_text(json.dumps(profile('sft', run_id='m72b-sft-fp32', output_dir='outputs/m7_runs'), indent=2), encoding='utf-8')"
.\venv\Scripts\python.exe -B -m experiments.run_m7_experiment --config m7-sft.json
.\venv\Scripts\python.exe -B -c "import json; from pathlib import Path; from experiments.m7_config import profile; Path('m7-dpo.json').write_text(json.dumps(profile('dpo', run_id='m72b-dpo-fp32', output_dir='outputs/m7_runs'), indent=2), encoding='utf-8')"
.\venv\Scripts\python.exe -B -m experiments.run_m7_experiment --config m7-dpo.json
```

The command that starts a model run adds `--execute-model`. It requires separate milestone authorization, a new run ID, and a passing resource preflight. Set `transport='adaptive_bundle'` when generating a separate adaptive profile. The default Member 1 checkout is `../federated-learning-engine`; pass `--member1-repo <checkout>` for another location. Its Git object store must contain `747faa88505ba9a163adb7ed6eeeb0782b70fc45`.

## Supported profiles

| Profile | Model and data | Rounds | Assigned examples and FedAvg weights | Local work | Resource floor |
| --- | --- | ---: | --- | --- | --- |
| SFT | Pinned cached TinyLlama, original M2 SFT adapter and cached Alpaca with four held-out examples | 1 | 5 and 5 | One example and one step per client per round at LR 0.0002 | 8.10 GiB available RAM |
| DPO | Pinned cached tiny GPT-2, M6-C1 initial adapter and reference digests, pinned HH-RLHF subset with five held-out pairs | 2 | 8 and 12 | One pair and one step per client per round at LR 0.001 and beta 0.1 | 2 GiB available RAM |

Both profiles use `client_0` and `client_1`, seed 42, batch size one, up to 128 tokens, CPU execution on Windows or Linux, and FP32 or `adaptive_bundle` transport. DP and masking are disabled. Preflight also requires at least 1 GiB free disk and memory load below 85%. Resource limits can be tightened. The resolved JSON contains exact model, adapter, dataset, partition and reference identities. The SFT profile expects the original local M2 adapter under `outputs/adapters/m2_sft_adapter`. Both profiles require their pinned model cache entries, and SFT requires the pinned Alpaca cache entry. DPO verifies the checked-in subset hash. Runtime package pins are PyTorch 2.13.0, Flower 1.37.0, Transformers 5.15.0, PEFT 0.20.0, Accelerate 1.14.0, Datasets 5.0.1, safetensors 0.8.0 and huggingface-hub 1.27.0. Dependencies were left as installed.

## Reused interfaces and evidence

- Member 1 supplies the shared `ExperimentConfig` checks, the exact `prepare_experiment_dir` helper from the pinned runner, and schema 1.0 event construction, validation, JSONL writing and run summary generation. The bridge verifies the pinned Git blobs and loads the directory helper without importing Member 1's training launcher.
- Member 2 supplies the SFT and DPO simulators, client-side subtraction, named schema v1, codecs, weighted reducer and centralized evaluators. Strict roster and weight checks precede decoding. The server builds and validates a candidate before publishing it. The DPO independent numerical check also runs before publication. Existing entry points retain their defaults.
- Actual run directories sit under `outputs` and cannot be reused. The bridge writes `resolved_config.json`, `resources.json` after preflight, `started.json` when execution begins, `events.jsonl` and `summary.json`. The exclusive run lock prevents simultaneous bridge runs. A completed run requires one baseline, ordered centrally evaluated rounds and one completed-step callback for every expected client and round. A bad candidate leaves the previous strategy adapter intact. A later evaluation failure marks the run failed even if the candidate already passed aggregation.
- Telemetry keeps baseline at round zero, separates local training loss from centralized held-out loss, and leaves unavailable measurements null. Extensions record assigned counts, processed counts, weights and completed steps separately. Fixtures use `synthetic` and `injected_fixture`, actual execution uses `live` and `actual_model`, and M7-1 replay remains `recorded`. Only approved fields are mapped into telemetry.

## Focused verification and next acceptance gate

`pytest -p no:cacheprovider -q tests/test_m7_unified_experiment.py tests/test_m7_recorded_replay.py` reported **35 passed in 2.48s** with no pytest warnings. The fixture tests cover bounded configuration, dispatch and evidence for both transports, roster failures, unchanged strategy state after candidate rejection, single subtraction at the client-to-transport boundary, centralized evaluation, missing or duplicate evidence, output collisions, privacy flags and sensitive-field rejection. They use lightweight arrays and pinned validator code without importing the ML runtime.

Windows showed 1.49 GiB of available RAM at 87% memory load during the final focused checks. M7-2B needs a resource-safe host with the pinned assets. Start with one real SFT FP32 round. Verify the canonical 88-tensor, 1,126,400-parameter schema, both client step callbacks, one baseline and one finite centralized round evaluation. Then validate the tiny GPT-2 FP32 DPO profile with four completed steps, a fixed reference and independent aggregation checks. Run adaptive profiles sequentially under separate run IDs using the same starting identities. Compare serialized payload bytes and observed results without imposing a compression ratio or quality target.
