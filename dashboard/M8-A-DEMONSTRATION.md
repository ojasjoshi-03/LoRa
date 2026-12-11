# M8-A practical demonstration

Open Command Center and select **Compare model responses**. Choose either historical M6-A SFT transport and a recorded prompt. The two saved rounds give identical continuations for both prompts in both transports. One answers Jupiter and trails off. The renewable-energy answer starts with wind and ends before a second source. The display preserves those outcomes. The original export lacks per-response timings, token counts and exact checkpoint hashes, so those fields appear as unavailable.

Use **Institution collaboration scenario** in Federation Explorer after selecting a recorded DPO run. The example organization names and preferences are illustrative. The roster, client allocation, aggregation weights, transport and held-out evaluation come from the selected run.

## Matched M7 inference in Colab

The local snapshot exists at `fe8a4ea1ffedaf415f4da2f062534de366a451e6` with its tokenizer. The original and three M7 adapters matched their recorded SHA-256 digests. Available host RAM was 1,564,119,040 bytes and the RTX 2050 reported 3,962 MiB free out of 4,096 MiB. FP32 weights alone require 4,400,193,536 bytes. The project Python environment has no `torch_cuda.dll`. These conditions block the verified FP32 path. Cached M6 DPO adapters remain separate from the matched M7 comparison.

1. Open a private Colab Linux GPU runtime. Use the existing [M7 v3 notebook](../member2_llm/EDI_M7_Integrated_Backend_v3.ipynb) to verify and extract the corrected v3 archive into `/content/edi_m7_backend_v3`. The v3 SHA-256 is `75d3928de915c883732b2eda99190e54f291f8340ef015de9c10f4c11fd98c3c`. Run the dependency setup and TorchAO check. Skip the experiment and training cells.
2. Upload `M8_Comparative_Inference_Supplement.zip`. Its SHA-256 is `ef761af37502144834bf13686ec056b383a1168980e7cb0e228b25e879d65531`. Verify and extract it with the existing package helper:

```python
import hashlib, sys
from pathlib import Path
root = Path("/content/edi_m7_backend_v3")
sys.path.insert(0, str(root))
from cloud.m7_archive import extract_package
payload = Path("/content/M8_Comparative_Inference_Supplement.zip").read_bytes()
assert hashlib.sha256(payload).hexdigest() == "ef761af37502144834bf13686ec056b383a1168980e7cb0e228b25e879d65531"
extract_package(payload, Path("/content/m8_inference"))
```

3. Generate the full matrix. Include `--prepare-model` only to acquire the pinned snapshot explicitly in Colab. Omit it when the specified cache directory already contains that snapshot. The script checks every model and tokenizer file, all adapter digests, and free host RAM and VRAM before loading weights. It loads one FP32 TinyLlama model and switches among four named adapters. The three novel prompts and greedy decoding settings are fixed before generation.

```bash
python -B /content/m8_inference/m8_comparative_inference.py \
  --workspace /content/edi_m7_backend_v3 \
  --model-dir /content/edi_m7_backend_v3/outputs/cloud_assets/tinyllama \
  --output /content/m8_comparative_inference.json --prepare-model
```

4. Download `/content/m8_comparative_inference.json` using Colab Files. Place it at `member2_llm/outputs/metrics/m8_comparative_inference.json` in the repository and reload the Playground. Its evidence reader verifies all four checkpoint identities, the expected prompt matrix and the generation contract. Keep all continuations, including identical or empty replies. No M8 M7-checkpoint outputs were generated during local development.

The original verified supplement above reproduces the 24-token configuration. To reproduce the approved 96-token configuration, extract a separate verified copy and change only `max_new_tokens` to `96` in its `m8_demo_contract.py`. Use a distinct `--output /content/m8_comparative_inference_96.json`. The validated exports for both configurations are already in the repository. Their recorded timings can vary on subsequent runs. [Both measured studies](M8-B1-IMPLEMENTATION.md)

## Synopsis traceability

Basis is the five commitments on page 3 of the [original synopsis](../docs/TY%20CS%20E%2014%20Synopsis%20(1).pdf).

| Objective | Status | Implementation and experimental evidence | Dashboard and remaining limit |
| --- | --- | --- | --- |
| Federated alignment without sharing raw local preferences | Partial | `federated/dpo_simulation.py`, `training/local_dpo.py` and M7 DPO FP32/adaptive exports verify local DPO and exchange of adapter deltas. | Federation and replay show logical clients. The runs shared a process and source dataset. Separate institutions and adversarial confidentiality are unverified. |
| Client-side LoRA | Verified in process | `federated/client.py`, `federated/adapter_schema.py` and M7 verify the schema and nonzero LoRA updates. DPO exports retain the frozen base digest. | Alignment Laboratory shows the LoRA schema and recorded metrics. No full-fine-tuning memory comparison exists. |
| Adaptive quantization and pruning | Verified at the serialized boundary | `compression/adaptive_policy.py` and matched M7 DPO exports verify different tiers and the measured uplink bytes. | Compression Laboratory. Physical network bandwidth and latency remain unmeasured. |
| Secure aggregation | Partial | Pinned Member 3 aggregation and `federated/controlled_privacy.py` verify weighted numerical cancellation and bounded representation with a trusted fixture. | Privacy Laboratory. Cryptographic confidentiality and protected multi-party execution remain unverified. |
| Interactive dashboard | Verified for recorded and synthetic execution | `dashboard/api/`, M7-5 browser acceptance and approved evidence validate replay, mechanisms and supervised synthetic jobs. | Command Center and Experiment Studio. Actual-model job launch through FedAlign has no verified run. |

## Secure aggregation gap

Member 3 pin `e05f498de2dca5c4a3920a74bfef76cf9e9691ed` generates canceling masks together. The controlled harness can see per-client input and mask data to check cancellation. The coordinator-facing numerical reducer accepts weighted masked numerators and rejects roster mismatches. Its assignment and positional schemas are validated, and the controlled path uses FP64 masked arithmetic and lossless gzip. Gzip supplies neither transport confidentiality nor authentication. The compiled allowlist rejects masking with lossy adaptive compression. Missing clients abort the round and there is no dropout recovery.

The pinned implementation has no authenticated key establishment, client-only pairwise secret generation, independent client/coordinator processes or collusion threshold. Objective 4 requires a reviewed protocol with authenticated key establishment and transport, masks derived in clients, coordinator isolation, a bounded integer or otherwise reviewed representation for the weighted sum, an explicit collusion and dropout model, and separate acceptance for compression ordering and failure recovery. This milestone adds no cryptographic protocol.
