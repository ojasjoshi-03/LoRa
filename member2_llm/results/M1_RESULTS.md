# M1 Results

## Environment Versions
The following exact dependency versions were resolved and installed:
- **torch**: 2.13.0
- **transformers**: 5.15.0
- **peft**: 0.20.0
- **datasets**: 5.0.1
- **accelerate**: 1.14.0
- **pytest**: 9.1.1
- **PyYAML**: 6.0.3

## Execution Configuration
- **Model**: `sshleifer/tiny-gpt2`
- **LoRA config**:
  - `r`: 8
  - `alpha`: 16
  - `dropout`: 0.05
  - `target_modules`: `["c_attn"]`

## Test Results
`pytest tests/` executed successfully.
- **Passed**: 3
- **Warnings**: 2 (HF tokenization warning and PEFT Conv1D fan_in_fan_out warning)

## Parameter Verification (Actual Measured Results)
```
Total parameters: 102842
Trainable parameters: 128
Trainable percentage: 0.1245%

Base model trainable parameters: 0
LoRA trainable parameters: 128
LoRA modules detected: 4

Base parameters frozen: PASS
LoRA parameters trainable: PASS
```

## Inference Output (Smoke Test)
```
Prompt:
The privacy preserving framework

Response:
The privacy preserving framework factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors
```
