# M7 integrated backend acceptance

**PASS.** Three actual TinyLlama Colab Tesla T4 simulations each completed one in-process federated round, two clients and two validated optimizer steps. All three started from the original M2 SFT adapter. SFT used Alpaca with 5/5 weights and four held-out examples over 284 target tokens. DPO used the pinned HH-RLHF subset with 8/12 aggregation weights, one processed pair per client and five held-out pairs. The two DPO runs match on model and dataset revisions, token plan, seed, learning rate, beta, initial adapter and frozen base and reference digests.

| Profile | Baseline → final held-out loss | Strict preference accuracy | Reward margin | Serialized uplink bytes | Max reference error |
| --- | --- | --- | --- | ---: | ---: |
| SFT FP32 | 2.091968751289475 → 2.074770000618948 | — | — | 9,033,728 | 9.313225746e-10 |
| DPO FP32 | 0.6931471805599453 → 0.6985542375671854 | 0/5 → 2/5 | -0.009017868042 | 9,033,728 | 9.313225746e-10 |
| DPO adaptive | 0.6931471805599453 → 0.7006695501664624 | 0/5 → 2/5 | -0.013475074768 | 1,993,782 | 1.024454833e-9 |

SFT training loss was 2.2481164932250977. Held-out loss fell by 0.01719875067052712 and calculated perplexity fell from 8.1008480302 to 7.9627148289. Both DPO baselines had five ties. Both final DPO losses increased and both margins remained negative. The adaptive run recorded 18% sparsity, 4.5309507258× serialized compression and 77.9295768037% fewer uplink bytes. DPO round times were 2.8186673870 s and 2.7917828470 s. Generalization, statistical equivalence and network bandwidth remain unmeasured.

| Adapter | Verified SHA-256 | Independently calculated L2 update from M2 SFT |
| --- | --- | ---: |
| SFT FP32 | `b0c889bbb8d9efe0612701455cec412aa9d26f6634d4e06973d8864cf98da806` | 0.1686023489583141 |
| DPO FP32 | `3cea95c4af613f02c96e71c764985945e04e41327744c1d465b4da8b59ff767b` | 0.7643368598928856 |
| DPO adaptive | `d818573f23b5735a41b1d41c79bd5426ee2a3a2231507adbd776bf9d777432be` | 0.6930771801439184 |

All 88 canonical FP32 tensors changed in each adapter. The 1,126,400 parameters and v1 schemas matched the original. Peak CUDA allocation was 4,779,085,824 bytes for SFT and 5,367,180,800 bytes for both DPO profiles. The approved exports record Python 3.13.16, PyTorch 2.14.1+cu130, Transformers 5.15.0, PEFT 0.20.0, Accelerate 1.14.0, Hugging Face Hub 1.27.0, safetensors 0.8.0 and no TorchAO.

## CUDA recovery

Recovery-1 recorded zero steps and failed during baseline evaluation in `causal_loss_sum` at PyTorch cross-entropy. The operator reproduced the strict deterministic CUDA failure in `nll_loss2d_forward_out_cuda_template`. Flattening the shifted logits and targets retained summed NLL, attention masking and ignored targets, with zero synthetic loss difference over 224 tokens. Both original and corrected source hashes matched on this checkout. The v3 builder also normalizes CRLF to LF before verifying the corrected source. [Diagnostics](../outputs/cloud/m7_integrated/sft-fp32--recovery-1/control/diagnostics.json) [Patch record](../outputs/cloud/m7_integrated/m7_loss_patch_record.json)

## Dashboard inputs

The run directories below `member2_llm/outputs/cloud/m7_integrated/` preserve the exact exported `events.jsonl`, `summary.json`, `approved_metrics.json` and `resolved_config.json`.

| Directory | Evidence |
| --- | --- |
| `sft-fp32--recovery-2/` | Recorded actual-model SFT |
| `dpo-fp32/` | Recorded actual-model DPO FP32 |
| `dpo-adaptive/` | Recorded actual-model DPO adaptive |
| `sft-fp32--recovery-1/` | Failed attempt with private diagnostic evidence |

Use the comparison for cross-run metrics, original archive hashes and adapter paths. Display replay as **recorded actual-model evidence**. Raw `live` fields describe the original execution. Controlled privacy fixtures and synthetic simulations carry separate provenance. [Machine-readable comparison](../outputs/metrics/m7_integrated_backend_comparison.json)

All three runs used `dp_enabled=false` and `masking_enabled=false`. Trusted SFT noise is disabled on Colab. Privacy evidence covers controlled full-schema fixtures and conditional ideal Gaussian accounting. Formal finite-precision DP, active end-to-end private training and cryptographic secure aggregation remain unverified.
