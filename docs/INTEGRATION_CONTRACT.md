# M7 integration contract

The M7 freeze records three completed TinyLlama simulations with SFT FP32, DPO FP32 and DPO adaptive uplink. Raw events keep their execution-time `live` value. Consumers replaying the archives should label them recorded actual-model evidence. Controlled privacy fixtures and synthetic simulations have separate provenance. [Dashboard evidence paths](../member2_llm/results/M7_INTEGRATED_BACKEND_RESULTS.md)

Member 2 owns model initialization, local training, the adapter schema, payload codecs, and aggregation. Member 1 provides experiment configuration, run management, and telemetry where those interfaces fit. M7-1 implements recorded replay. The live bridge requirements below define acceptance for a later checkpoint.

## Run identity and configuration

| Area | Required contract |
| --- | --- |
| Run identity | Unique run ID and immutable resolved config. Record the model ID and revision, tokenizer and template identity, training and held-out dataset revisions and split fingerprints, initial adapter digest, adapter schema version, and execution mode. |
| Adapter schema v1 | Named, lexically ordered FP32 tensors. Every key, shape, and dtype must match the agreed manifest before positional transport or aggregation. The verified TinyLlama PEFT schema has 88 tensors and 1,126,400 parameters. The 22 `v_proj.lora_B` tensors are `(256, 8)`. Derive the schema from the real saved adapter rather than a synthetic fixture. |
| SFT | Declare partition membership, local optimizer step budget, batch size, seed, learning rate, and sequence cap. Wire genuine held-out evaluation on the global adapter. Keep local training and held-out loss separate. |
| DPO | Declare beta, sequence cap, tokenizer and EOS handling, preference-pair partition, local optimizer step budget, and fixed reference identity. The verified M6-C2 baseline uses the original SFT policy as reference. Reference scores stay fixed across clients, rounds, and compared transports. |
| Counts | `assigned_pairs_by_client` measures retained shard size. `processed_pairs_by_client` measures pairs used in that round. `aggregation_weights` are the positive integer weights for FedAvg. In M6-C2 the weights are 8 and 12, while each client processes one pair per round. SFT uses the same distinction with examples. Explicitly label optimizer-step counts separately. |

## Update and round contract

Each client receives the round's global adapter. A trainer that returns **updated local weights** requires one subtraction, `delta = local − incoming_global`. A backend that returns deltas already owns that subtraction. A protocol bridge may forward or encode those deltas directly. The server applies `global_next = global + sum(weight × decoded_delta) / sum(weight)`. The reference policy is separate from incoming global weights.

| Wire type | Payload and validation |
| --- | --- |
| FP32 Flower arrays | Ordered `numpy.ndarray` tensor payloads plus a schema identity in the surrounding contract. Verify names through the canonical manifest, then verify count, shapes, FP32 dtype and finite values on decoded arrays. |
| `adaptive_bundle` | Member 2's explicitly tagged single-byte bundle with the named compressed manifest. Decode and reconstruct before validating against schema v1 and applying weighted aggregation. The independent aggregation reference uses these reconstructed values. |

Freeze the expected client roster before each round. Require one successful response per expected client, with the correct round, schema and incoming-global identity. For DPO validate the frozen reference identity. Reject duplicate or unknown client IDs, missing clients, non-OK fits, malformed payloads, or invalid weights. Full participation is the integration baseline.

Construct and validate a candidate aggregate and candidate global state before committing it. A failed round leaves the previous global state intact and emits failure evidence. A completed run requires exactly the configured round set and local steps for every roster member; a zero process exit code alone is insufficient. Keep centralized held-out evaluation attributable to the committed global state. Its failure should remain visible even when parameter aggregation succeeded.

## Compression and privacy compatibility

| Combination | M7 contract |
| --- | --- |
| FP32 without active privacy | Verified transport baseline. |
| Adaptive compression without active privacy | Verified transport baseline. |
| DP-only | Pending a whole-update sensitivity bound, mechanism and accounting validation, and a defined release boundary. |
| DP plus adaptive compression | Pending release-contract validation, including metadata, transformation order, and privacy accounting. |
| Weighted masking with lossless transport | Pending weighted cancellation, denominator semantics, active-set and dropout behavior, and an agreed threat model. |
| Masking followed by nonlinear lossy compression | Unsupported. Client-specific nonlinear reconstruction can leave a mask residual in the aggregate. |

Exclude raw prompts, responses, training data, individual parameter updates, masks, noise seeds, and sensitive error details from telemetry. Disabled DP and masking are explicit boolean fields. Unavailable privacy parameters are null. Publishing a metric, count, or compression statistic in a future active-privacy mode requires release-contract review.

## Package boundary

Use Member 2's pinned execution environment for its verified modes, including Flower 1.37.0. Member 1's application sign-off used Flower 1.33.0. Keep the app-launch compatibility check separate from replay. Avoid overlapping editable packages such as the two `federated-rlhf` distributions or generic `client` and `server` namespaces. The replay bridge loads only Member 1's standard-library telemetry file from its pinned Git revision and verifies the blob SHA-256. It does not invoke the synthetic experiment config or the Flower subprocess runner. [Member 1 telemetry at the pinned revision](https://github.com/Jkapil-dev/federated-learning-engine/blob/747faa88505ba9a163adb7ed6eeeb0782b70fc45/experiments/telemetry.py)

## Recorded telemetry v1.0

Use the upstream event builder, validator, JSONL writer, and summary writer. The upstream validator accepts additional top-level keys, so replay stores optional additions under `extensions.m7_recorded_v1` and validates each event with the unchanged upstream validator. The replay validator additionally checks nested keys for sensitive fields. Consumers that understand only v1.0 can ignore `extensions`.

| Field or event | Recorded mapping |
| --- | --- |
| Provenance | `data_source` is `recorded` for replay. The independent `origin_kind` describes the original experiment, with `measured_model` used here. A synthetic replay would retain a synthetic origin. Preserve model name, training method, original execution mode, source artifact hashes and upstream telemetry revision. |
| `baseline_evaluation` | Round zero contains held-out metrics and tie count. It has zero optimizer steps and zero completed clients, with null training, communication and round timing fields. It never contributes to completed-round counts. |
| `round_completed` | Weighted client pre-step DPO loss goes to `training_loss`. Global held-out DPO loss goes to `validation_loss`, and global held-out preference accuracy goes to `preference_accuracy`. They have separate sources. |
| `run_failed` | Signals source failure or incomplete evidence without forwarding raw failure text. Preserve earlier verified rounds. The summary distinguishes failed from incomplete. Client counts in this event describe confirmed activity for the event. |
| Communication | `original_uplink_bytes` is the same-update FP32-equivalent serialized payload. `transmitted_uplink_bytes` is the actual serialized payload. Calculate ratio as original divided by transmitted, and reduction as `100 × (1 − transmitted / original)`. Aggregate run ratios from total bytes. The numbers describe serialized uplink, outside physical network throughput. |
| Sparsity, time and errors | Weight recorded client sparsity fractions by aggregation weight and convert to percent when every client supplies a value. Use the recorded round elapsed duration. `aggregate_error` is a text diagnostic or null. The numerical FedAvg error has its own extension field. Preserve full telemetry precision for wire ratios and elapsed time. |
| Extensions | `held_out` holds DPO loss, chosen and rejected rewards, margin, preference accuracy, evaluated pairs and tie count. Additional fields carry assigned counts, processed counts, aggregation weights, optimizer-step counts, frozen-state integrity, numerical aggregation error and provenance. The summary extension carries verified round and byte totals. |

Initial accuracy of zero means five ties in these measured records. Unknown numeric measurements stay null, including baseline payload and elapsed time, and FP32 sparsity where it was unreported. Telemetry is ready for recorded dashboard review. Live orchestration remains outside M7-1.
