# M2-B Results: Model and Dataset Preparation

## Pipeline Components
- **Model**: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- **Tokenizer**: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- **Dataset**: `tatsu-lab/alpaca`
- **Dataset Selection**: Exactly 100 examples (deterministic first 100)
- **Dataset Fields (before formatting)**: `instruction`, `input`, `output`
- **Dataset Fields (after formatting)**: Added `text` field
- **Formatting Method**: Model-independent formatting using standard Alpaca prompt template

## LoRA Configuration
- **Target Modules**: `["q_proj", "v_proj"]`
- **Rank (r)**: `8`
- **Alpha**: `16`

## Parameter Statistics
- **Total Parameters**: `1,101,174,784`
- **Trainable Parameters**: `1,126,400`
- **Trainable Percentage**: `0.10%`

## Validation Results
- **Tokenization Validation**: PASS. The formatted examples were successfully tokenized.
- **SFTTrainer Construction Result**: PASS. The SFTTrainer constructed successfully, proving the model and dataset are SFT-ready.
- **Tests**: PASS. (`tests/test_dataset.py`, `tests/test_m2_model.py`, and `tests/test_model_lora.py` all passed).

*Note: No training metrics (loss, time, etc.) are reported as actual training has not yet occurred.*
