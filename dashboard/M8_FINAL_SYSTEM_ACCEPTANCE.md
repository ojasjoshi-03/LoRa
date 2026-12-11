# FedAlign final system acceptance

**Scoped technical acceptance PASS.** The recorded demonstration, local mechanism workbenches, guarded synthetic execution and integrity checks passed. Faculty visual approval and open research objectives are separate from this decision.

## Scope and architecture

FedAlign evaluates a privacy-preserving federated LLM alignment prototype. Flower logical clients train LoRA adapters and exchange their updates. The coordinator adds a sample-weighted mean of the decoded updates to the global adapter. The adaptive codec chooses a compression tier by Frobenius norm, prunes the lower tier and applies INT8. The local FastAPI and React dashboard connects validated evidence, bounded numerical workbenches and supervised synthetic jobs. The accepted model runs used one process. The institution scenario is conceptual.

The checkpoint incorporates the M7-FREEZE backend, M7-3A dashboard foundation, M7-3B interactive views, M7-5 execution and M8-A through M8-B2 comparative inference and UAT corrections. [Backend](../member2_llm/results/M7_INTEGRATED_BACKEND_RESULTS.md) · [Execution](M7-5-INTEGRATION.md) · [Comparative inference](M8-B1-IMPLEMENTATION.md) · [Manual UAT](M8-B2-IMPLEMENTATION.md)

## Original synopsis objectives

| Objective | Verified evidence | Acceptance and remaining limit |
| --- | --- | --- |
| Federated alignment using human feedback | Actual DPO, client-side LoRA optimization, delta exchange, weighted aggregation and comparative inference | Substantial in-process prototype. Institutional isolation and adversarial confidentiality remain unverified. |
| Client-side LoRA | Frozen base, canonical 88-tensor schema, 1,126,400 trainable parameters and nonzero adapter updates | Verified in process. No full-fine-tuning memory comparison. |
| Adaptive update compression | Norm-based tiering, pruning, INT8 and measured matched transport payloads | Verified at the serialized boundary. Physical throughput, latency and network costs are unmeasured. |
| Secure aggregation | Controlled weighted numerical masking, cancellation and aggregation, with clipping and Gaussian noise | Partial. Authenticated key establishment, client-only secrets, coordinator isolation, protected multiparty execution and dropout recovery remain unverified. |
| Interactive dashboard | Seven sections, actual-model records, inference, mechanisms, supervised synthetic jobs, telemetry and evidence registration | Verified for recorded evidence and supported synthetic execution. Actual-model dashboard launch remains unverified. |

The five objectives come from page 3 of the [project synopsis](../docs/TY%20CS%20E%2014%20Synopsis%20(1).pdf).

## Verified research results

| M7 run | Held-out baseline → final loss | Strict DPO preference | Serialized uplink | Final reward margin |
| --- | ---: | ---: | ---: | ---: |
| SFT FP32 | 2.0919687513 → 2.0747700006 | — | 9,033,728 bytes | — |
| DPO FP32 | 0.6931471806 → 0.6985542376 | 2/5 | 9,033,728 bytes | −0.0090178680 |
| DPO adaptive | 0.6931471806 → 0.7006695502 | 2/5 | 1,993,782 bytes | −0.0134750748 |

Each completed run used two logical clients, one round and two validated optimizer steps. Across the three accepted runs the ledger records six steps. SFT evaluated four held-out examples and 284 target tokens. Its calculated final perplexity is 7.962715. Both DPO experiments started from the original M2 SFT adapter. Both held-out DPO losses increased and their mean reward margins stayed negative. Adaptive sparsity was 18%. It saved 7,039,946 serialized bytes, a 4.53095× ratio or 77.9296% reduction. [Validated comparison](../member2_llm/outputs/metrics/m7_integrated_backend_comparison.json)

All accepted model runs had DP and masking disabled. In the separate full-schema controlled fixture, whole-update clipping targeted 1.5, Gaussian coordinate RMS values were 0.59934935 and 0.60052392 at nominal standard deviation 0.6, and weighted lossless masking agreed with the independent reference within 9.5350e−8 maximum FP32 candidate error. The fixture establishes numerical behavior for synthetic inputs. Conditional ideal Gaussian accounting does not establish finite-precision runtime DP. [Controlled fixture](../member2_llm/results/M7_4B_PRIVACY_READINESS_RESULTS.md)

| Tesla T4 FP32 inference | Valid responses | M2/M7 SFT exact | Changes vs. M2 by DPO FP32 and adaptive | DPO FP32/adaptive exact |
| --- | ---: | ---: | ---: | ---: |
| 24-token cap | 12 | 3/3 | 1/3 each | 3/3 |
| 96-token cap | 12 | 3/3 | 3/3 each | 3/3 |

Both use the pinned TinyLlama and tokenizer revision, four approved adapters, three predefined prompts and greedy decoding. The notebook continuation adds paper mache and scrapbooks after DPO, and both compared outputs hit the cap. The bicycle outputs exceed the requested one-sentence format. On unit conversion the two SFT checkpoints answer 10.5 litres and the two DPO checkpoints answer 525 litres. The correct value is 0.75 litres. Observed changes leave quality improvement unestablished. Three exact matches leave statistical equivalence and generalization unestablished. Inference records add no training profiles or optimizer steps. [24-token export](../member2_llm/outputs/metrics/m8_comparative_inference.json) · [96-token export](../member2_llm/outputs/metrics/m8_comparative_inference_96.json)

## Artifact integrity

The tracked historical output tree matches `ac1c36380b852f15ace9943834ec1252b44476a6` in Git, including configurations, telemetry and recovery-1 failure evidence. The only verified-run source changes since that checkpoint are a PID-bearing exclusive lock and a synthetic-only round telemetry callback. The final job-registry fix synchronizes reads with atomic updates and retries transient Windows sharing conflicts. It does not change training or compression.

| File | Verified SHA-256 |
| --- | --- |
| Original M2 SFT adapter | `ba77b41e54efa962878d61c17bf0a50cad5ae4ec3b94f895b567d3d1bf05eb6d` |
| M7 federated SFT adapter | `b0c889bbb8d9efe0612701455cec412aa9d26f6634d4e06973d8864cf98da806` |
| M7 DPO FP32 adapter | `3cea95c4af613f02c96e71c764985945e04e41327744c1d465b4da8b59ff767b` |
| M7 DPO adaptive adapter | `d818573f23b5735a41b1d41c79bd5426ee2a3a2231507adbd776bf9d777432be` |
| Local corrected v3 Colab ZIP | `75d3928de915c883732b2eda99190e54f291f8340ef015de9c10f4c11fd98c3c` |
| Corrected causal-loss source, LF | `a0d2e9f325e09bdad8cdb1b9c8cbefee62ef6ec79d9c789e4c3a6a00208a5e87` |
| 24-token export | `5e30ab4f3e4e8e3c1c7d74409455af75f41f564ba13379df9a9c5e78a22c3dd7` |
| 96-token export | `ad49fb57846915509d3b561d684b70af8496a0f981ab27cbc8f0d050fce416fd` |

The M8 JSON files are byte-identical to their original Downloads copies. The amended Colab loss uses a flattened layout to preserve deterministic CUDA evaluation. No model weights were loaded for this acceptance.

## Dashboard and manual UAT

| Section | Accepted workflow |
| --- | --- |
| Command Center | Recorded metrics, interactive architecture, run selection, practical links and synopsis matrix |
| Federation Explorer | Visible zoom, pan, reset, node selection, run and round selection, conceptual lifecycle and genuine client allocation |
| Alignment Laboratory | LoRA evidence, SFT/DPO interpretation, 96-token default, alternate budgets, prompts, exact matches, differences and provenance |
| Compression Laboratory | Matched recorded actual-model region, branching codec explanation and a separate computed synthetic workbench |
| Privacy Laboratory | Local clipping, Gaussian noise, weighted masking, conditional accountant and controlled fixture evidence |
| Experiment Studio | Recorded replay, guarded preflight, genuine synthetic telemetry, cancellation and evidence registration |
| Evidence Vault | Search, source/status filters, approved downloads and separate recorded inference exports |

The original manual cancellation failure’s cause remains unconfirmed. M8-B2 verified the prominent control, a real cancellation, exclusion of cancelled evidence, a successful next run and 409 for late cancellation. This freeze found and repaired a separate Windows job-record sharing race. The failed SFT attempt has no completed round, the successful retry records one example per client, and for transport-only jobs the processed training count is inapplicable. The compression chart and inference agreement stayed unchanged when synthetic inputs changed. The graph walkthrough highlights conceptual stages and retains a separate recorded timeline. [UAT evidence and details](M8-B2-IMPLEMENTATION.md)

The verified M7-5 and M8-B2 FP32 synthetic jobs each recorded two clients, two rounds and 5,778,432 uplink bytes per round, with zero optimizer steps and no model loss. Each completed run carries a unique identifier and isolated directory. The cancelled jobs have no approval marker and the follow-up jobs are registered. Actual-model launch remains governed by preflight and was not performed for acceptance. Working screenshots document the actual browser views. Faculty visual approval remains subjective and separate from technical verification.

The final guarded adaptive synthetic run `studio-c4dcca20ed2843ddb2ee193d51a95614` completed one round with two clients, zero optimizer steps and no model loss. It registered 1,188,799 serialized bytes against a 5,778,432-byte FP32 equivalent. The actual-model training KPIs and matched comparison remained equal before and after registration. This is a synthetic transport measurement.

## Reproducibility and audit

Once dependencies and assets are installed, the dashboard starts using `dashboard/start.ps1` and serves [localhost](http://127.0.0.1:8765/). Recorded mode uses local fonts, assets and approved evidence. The browser acceptance routes only same-origin requests and exercises the local codec and privacy mechanisms against existing runtimes. Initial package acquisition or a new Colab run may require external access. [Demo setup and fallback](DEMO_GUIDE.md)

The audit follows displayed values to approved evidence, real computation, current process and resource readings, or explicit user inputs. Actual training counts exclude synthetic jobs and inference. Browser overrides use isolated response fixtures for payloads, loss, client roster and allocations, optimizer steps, exact text, token counts and API failure. Unit fixtures reject missing responses, invalid checkpoint hashes and unsupported decoding settings. Pinned IDs and reviewed hash-bound commentary remain allowable metadata. No fake response, metric, job percentage or training progress supplies a missing value.

### Focused commands

| Command from `dashboard` | Result |
| --- | --- |
| `python -B -m unittest discover -s tests -q` | 22 passed, including the deterministic Windows sharing retry |
| `node --experimental-strip-types --test tests/response-diff.mjs tests/federation-evidence.mjs` | 4 passed |
| `npm.cmd run build` | TypeScript and production bundle passed |
| `$env:FEDALIGN_SKIP_SCREENSHOTS='1'; node tests/browser.mjs` | Final Chrome and offline mutation pass, recorded in the freeze checkpoint |

The curated actual Chrome captures are under `dashboard/screenshots/m8-final/` on the review machine. They reuse the verified comparison, topology, codec, cancellation, blocked preflight, presentation and Vault captures. Generated images and ZIPs stay local.

**Decision scope.** Engineering acceptance covers the integrated recorded prototype, local mechanisms and supported synthetic execution. Scientific limits remain institutional isolation, cryptographic secure aggregation, formal finite-precision DP, physical network performance, actual-model dashboard launch and generalization. Local live inference remains unavailable. [Progress and evidence links](M8_FINAL_PROGRESS.md)
