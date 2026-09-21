# Technical Decisions

**Decision ID:** 001
**Date:** 2026-08-12
**Decision:** Selected `sshleifer/tiny-gpt2` as the default smoke test model.
**Reason:** It is lightweight enough to reliably run on the development machine without a GPU, facilitating fast verification of the pipeline.
**Alternatives considered:** TinyLlama, Phi, Qwen (heavier, requiring more resources for simple smoke testing).
**Impact:** Allows rapid prototyping and testing of LoRA attachments.
**Status:** PROVISIONAL

**Decision ID:** 002
**Date:** 2026-08-12
**Decision:** Target modules for LoRA are set to `["c_attn"]`.
**Reason:** This is the standard target for GPT-2 architectures, ensuring attention weights are fine-tuned.
**Alternatives considered:** Fine-tuning all linear layers.
**Impact:** Minimal parameter footprint during tuning.
**Status:** PROVISIONAL

**Decision ID:** 003
**Date:** 2026-08-19
**Decision:** Use TRL 1.10.0 instead of TRL 0.8.6.
**Reason:** TRL 0.8.6 was incompatible with the project's Transformers 5.15.0 environment because of the Trainer API change involving the tokenizer argument. TRL 1.10.0 was tested successfully with the existing M1 dependency stack.
**Impact:** Allows SFT/DPO training to proceed smoothly.
**Status:** VERIFIED

**Decision ID:** 004
**Date:** 2026-08-19
**Decision:** TinyLlama LoRA target modules = ["q_proj", "v_proj"]
**Reason:** Lightweight initial configuration for the M2 feasibility experiment.
**Impact:** Avoids broad tuning across all MLPs during early testing.
**Status:** VERIFIED

**Decision ID:** 005
**Date:** 2026-09-20
**Decision:** ΔLoRA extraction, symmetric INT8 quantization, and deterministic norm-based adaptive compression policy.
**Reason:** LoRA updates extracted from `outputs/adapters/m2_sft_adapter/` contain 88 trainable weight tensors (1,126,400 parameters). Transmitting raw FP32 requires 4.31 MB per client. INT8 per-tensor quantization achieves 3.87x compression with low error (MAE 2.78e-5). Magnitude pruning at 50% achieves 1.88x with exact bitmask indexing. The adaptive policy categorizes updates using median Frobenius norm: high-impact updates receive INT8 quantization (100% density preserved), while low-impact updates undergo 50% magnitude pruning + INT8 quantization, yielding 4.53x overall compression (0.95 MB payload) with low reconstruction error (MAE 6.38e-5).
**Alternatives considered:** Fixed uniform INT4 quantization (higher error), stochastic gradient quantizers (non-deterministic).
**Impact:** Provides an efficient, explainable, federation-ready parameter exchange baseline for decentralized federated rounds.
**Status:** VERIFIED

