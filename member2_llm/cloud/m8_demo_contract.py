"""Pinned identities and predefined prompts for the comparative inference demo."""

MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
REVISION = "fe8a4ea1ffedaf415f4da2f062534de366a451e6"
CHECKPOINTS = {
    "m2-sft": ("Original M2 SFT", "m2_sft_adapter", "ba77b41e54efa962878d61c17bf0a50cad5ae4ec3b94f895b567d3d1bf05eb6d"),
    "m7-sft": ("M7 federated SFT", "m7_cloud_sft_fp32", "b0c889bbb8d9efe0612701455cec412aa9d26f6634d4e06973d8864cf98da806"),
    "m7-dpo-fp32": ("M7 DPO FP32", "m7_cloud_dpo_fp32", "3cea95c4af613f02c96e71c764985945e04e41327744c1d465b4da8b59ff767b"),
    "m7-dpo-adaptive": ("M7 DPO adaptive", "m7_cloud_dpo_adaptive", "d818573f23b5735a41b1d41c79bd5426ee2a3a2231507adbd776bf9d777432be"),
}
PROMPTS = {
    "notebook-reuse": "Suggest two ways a school club can reuse half-empty notebooks.",
    "bike-safety": "Explain why a bicycle bell is useful in one sentence.",
    "unit-conversion": "A bottle contains 750 millilitres. How many litres is that?",
}
DECODING = {"do_sample": False, "num_beams": 1, "max_new_tokens": 24, "use_cache": True}
SOURCE = "recorded_actual_inference"
