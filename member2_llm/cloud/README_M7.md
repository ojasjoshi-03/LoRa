# Integrated M7 Colab backend v3

Open `EDI_M7_Integrated_Backend_v3.ipynb` in a private Linux Colab GPU session. Paste the v3 SHA-256 and use the previously uploaded ZIP if present. The extraction target is a fresh `/content/edi_m7_backend_v3` directory. Install the pinned requirements with the notebook's CUDA PyTorch constraint and restart if needed. Check TorchAO, verify upstream sources and prepare assets. Start with `sft-fp32` and a fresh attempt ID. Run its preflight, worker and export cells. Proceed separately with DPO FP32 and DPO adaptive using the same attempt ID for comparison.

| Profile | Acceptance |
| --- | --- |
| `sft-fp32` | Two clients, weights 5/5, one step each, one round, four disjoint Alpaca holdout rows. Full-roster validation and separate FP64 aggregation audit precede global publication. |
| `dpo-fp32` | Two clients, weights 8/12, one step each, one round, five disjoint HH-RLHF test pairs. Frozen initial M2 SFT reference, unchanged base digest and separate FP64 aggregation audit. |
| `dpo-adaptive` | Same setup as DPO FP32 with adaptive uplink. The summary compares input and reference identities before reporting cross-run reduction. |
| `trusted-sft-noise` | Disabled on Colab. A hosted runtime has not been accepted as the trusted, non-exporting environment required by the release contract. |

The Linux preflight requires at least **9,232,031,744 bytes of free RAM (8.60 GiB)**, **7,889,854,464 bytes of free CUDA VRAM (7.35 GiB)** and **5,368,709,120 bytes of disk (5 GiB)** at host load below **85%**. The RAM gate rises on larger hosts because the reserve is the greater of 2 GiB and 15% of effective host or cgroup RAM. The worker rechecks resources before loading weights. The watchdog stops a worker at 90% host load or below 1 GiB available RAM.

The runtime retains its CUDA build of PyTorch (M6-C2 used 2.14.1+cu130) and checks the pinned Python package dependencies. If preflight reports incompatible optional TorchAO, remove it in Colab only and restart the Python session before preflight. No quantization or mixed precision is used.

The package contains Member 2's adapter, the pinned MIT-listed HH-RLHF subset, configuration, runner and telemetry bridge. Member 1's pinned license file is empty and Member 3's pinned tree has no license file. The ZIP therefore carries their repository URLs, exact commits and expected blob hashes without redistributing their code. The setup cell fetches the needed Git objects directly from each upstream into runtime-local bare stores. It requires upstream connectivity and access. No teammate checkout is assumed.

Asset setup fetches the pinned TinyLlama checkpoint and one 24,246,638-byte Alpaca Parquet shard, then checks the Alpaca SHA-256. SFT reads rows 0–103, assigns 0–9 and processes one example per client. Its preflight fingerprints the two scheduled training examples and four holdout examples with the actual TinyLlama tokenizer. DPO uses the bundled official train/test subset and existing deterministic 40/60 shard split. Result exports require completed unified telemetry, approved metrics and a schema-checked adapter. The input ZIP excludes base-model weights.

## Recovery and diagnostics

The v1 notebook passed Colab setup and preflight on a Tesla T4. The SFT worker failed before baseline verification. Its exception and temporary files were unavailable, so the original cause remains undetermined. The reported two steps in the failure event are inconsistent with zero validated steps in the summary. v2 counts validated optimizer callbacks cumulatively and separately per round. It also checks the TinyLlama DPO profile against the TinyLlama adapter schema.

An attempt ID reserves separate control and run directories. A failed preflight or worker consumes that identity. After review, choose a fresh ID for any authorized retry and keep the earlier attempt directory. The notebook automatically offers a diagnostic ZIP after a failed preflight or worker. You can also run `python -B -m cloud.m7_colab_runner diagnostics --profile sft-fp32 --attempt recovery-1` to export the approved files. The private diagnostics contain phase, exception type and structural traceback frames. Exception messages, source lines and locals are omitted. Dashboard telemetry keeps generic failures. Diagnostic and result exports are disabled for trusted SFT noise.

Recovery-1 diagnostics locate the failure at baseline cross-entropy. The operator reproduced the nondeterministic CUDA kernel error under strict determinism. Flattening the shifted scores and targets preserved the summed loss over 224 tokens and recovery-2 completed. Both DPO profiles also completed. v3 packages the verified correction. [Integrated backend results](../results/M7_INTEGRATED_BACKEND_RESULTS.md)
