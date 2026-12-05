# M5-B1 Results

**PASS** on December 6, 2026. The Member 2 Flower simulator now uses a shared adapter schema and a replaceable privacy pass-through.

## Adapter and processor contract

- Schema version 1 uses lexically ordered tensor names and records each tensor's shape and FP32 dtype. The saved TinyLlama PEFT adapter contains **88 tensors and 1,126,400 trainable parameters**, including 22 `v_proj.lora_B` tensors with shape `(256, 8)`.
- `AdapterSchema.to_manifest()` and `AdapterSchema.from_manifest()` expose the JSON-compatible contract. The simulator returns the manifest as `adapter_schema`. Validation rejects malformed schema entries, missing and unexpected tensor names, incorrect shapes, and invalid dtypes.
- The processor receives named tensors and returns ordered arrays. The client checks the output against the schema and compares every FP32 value bit for bit before optional compression. The processor call fixes `enable_dp=False` and `mask=None`.
- The built-in processor works with Member 2 alone. With Member 3's checkout on the Python import path, `run_federated_simulation(privacy_processor_factory=PrivacyEngine)` uses its processor instead. Flower retains the existing FP32 array and `adaptive_bundle` formats.

## Verification

The full offline test run reported **56 passed, 6 warnings in 79.78s**. All **29 existing tests** and **27 new M5-B1 cases** passed, including real TinyLlama SFT in both transport modes. The run used the existing environment and cached Hugging Face assets.

Two synthetic Flower clients used the real adapter schema and sample weights of 30 and 70. The independent reference used float64 arithmetic to add the weighted delta to the initial adapter. The adaptive reference used the decoded deltas.

| Mode | Maximum absolute error across the final adapter | Member 3 engine versus built-in |
| --- | ---: | --- |
| FP32 | `4.28408384e-09` | Exact final adapter equality |
| Adaptive compression | `3.91155482e-09` | Exact final adapter and compression metrics equality |

The Member 3 check used its actual `PrivacyEngine` at `32bfd9f`. The adaptive round achieved **4.5314×** serialized uplink compression. The weighted checks were repeated with `PYTHONHASHSEED=0`.

## Remaining integration

M5-B1 has no known blocker. The checks cover the in-process Flower simulator. Multi-process orchestration, differential privacy, and secure aggregation remain separate integration work.
