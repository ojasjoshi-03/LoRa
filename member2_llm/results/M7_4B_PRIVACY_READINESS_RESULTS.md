# M7-4B privacy readiness

**Controlled verification passed. Actual-model and formal privacy acceptance are pending.** The full-schema fixture uses the saved M2 adapter with generated deltas. No base-model weights were loaded and no local or cloud training ran.

## Measured full-schema fixture

| Check | Result |
| --- | --- |
| Schema | 88 canonical FP32 tensors, 1,126,400 parameters, including 22 `v_proj.lora_B` tensors of shape `(256, 8)` |
| Assigned weights | 8 and 12 |
| Whole-update clipping | L2 norms 3.35132628 and 3.35870832 both clipped to 1.5 |
| Gaussian noise | Expected σ 0.6. Measured coordinate RMS 0.59934935 and 0.60052392 |
| Ordinary FP32 | 9,033,728 serialized Flower tensor bytes. Maximum FP32 candidate error versus independent FP64 reference 2.54064798533e-7 |
| Lossless FP64 masked numerators | 17,370,040 serialized Flower tensor bytes, including binding headers. Maximum FP32 candidate error 9.53499692535e-8 |
| Cost | 5.780 s for the complete fixture including validation, both transports and comparisons. Peak traced allocations 122,224,449 bytes (116.6 MiB). This measures fixture allocations and excludes pre-existing runtime allocations |
| Focused checks | 64 passed in 50.12 s. Available host RAM before import, after import and after testing was 2.807, 2.652 and 2.485 GiB |

The lossless masked fixture increased serialized tensor bytes by 92.28%. These measurements exclude RPC overhead and network effects. Mask arithmetic retains the relative tolerance with no absolute floor. Publication checks a single FP32 rounding against the candidate's magnitude and independently rejects complete erasure of a nonzero aggregate coordinate. Roster, payload binding, finite-value, overflow and atomicity checks run before publishing a masked candidate.

## Accounting and runtime gates

The planning accountant uses the ideal Gaussian zCDP mechanism, replace-one-client adjacency, a fixed public roster and weights, and additive composition without amplification. For 8 and 12, aggregate sensitivity is `1.2C`. Individual noisy updates use `2C` and individual noise scale, even when the receiver sees the entire joint set of noisy client submissions. Raw-update observation has no bound. For the test case with multiplier 1 and two releases, composed ρ is `36/13` for the mean only and `4` for the individual noisy observations. There is no runtime ε/δ budget. Finite-precision sampling, transport and failure transcripts still require analysis. [Privacy release contract](../../docs/PRIVACY_RELEASE_CONTRACT.md)

| Mode | Runtime gate and next acceptance |
| --- | --- |
| FP32 and adaptive compression, privacy disabled | Existing profiles remain enabled. |
| Clipping and noise, SFT FP32 | Separate trusted, non-exporting opt-in is wired and tested through the normal client and runner interfaces. First actual run requires the pinned SFT assets and the resource gate. It must verify the baseline, both optimizer steps, both processed deltas and one accepted round, with no measured telemetry or adapter emitted. |
| DPO with noise, or adaptive compression with noise | Disabled. DPO needs a separate interface acceptance test. Adaptive requires a release contract for metadata and side channels. |
| Weighted lossless masking, alone or after clipping and noise | Full-schema synthetic arithmetic and transport verified. Actual-model modes stay disabled pending realistic precision and peak-memory measurements, and a separately reviewed non-fixture protocol. |
| Masking followed by nonlinear lossy compression | Rejected. |

## Colab handoff

Reuse M6-C2's allowlisted archive builder and Linux resource helpers. Extend a separate M7 allowlist with the unified runner, SFT/data/evaluation modules, the new privacy modules, and verified minimal Git object stores for Members 1 and 3. Keep the pinned adapter and dataset/model identities and exclude base weights, credentials, teammate working trees and previous outputs. Use the CPU profile and its existing runtime pins, and confirm that Colab's CPU setup satisfies them before training. The trusted SFT option raises the current physical RAM requirement by 128 MiB to about 8.22 GiB. Do not reuse the M6-C2 notebook's public artifact export cell for this mode.

For a later authorized smoke run, use a new bounded SFT FP32 profile. Supply the three-key options JSON `{"trusted_no_export":true,"clipping_bound":1.5,"noise_multiplier":0.4}` to `python -B -m experiments.run_m7_experiment --config <profile.json> --experimental-noise <options.json>` for validation. Add `--execute-model` only for the actual run. Keep all process diagnostics and completion state within the trusted environment. This milestone did not build a Colab archive or validate the target runtime.
