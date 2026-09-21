# Goal Description

The goal of this implementation plan is to establish the first milestone (M1) for MEMBER 2's module in the "Privacy-Preserving Federated LLM Alignment Framework" research project. The scope is strictly limited to proving the local LLM and LoRA component works before any federated integration. 

This covers:
1. Project structure setup.
2. Python dependency configuration (`requirements.txt`).
3. Model loading (using a small model like `gpt2` for smoke testing).
4. Tokenizer loading.
5. Simple text generation.
6. LoRA configuration.
7. LoRA attachment.
8. Parameter statistics (calculating trainable percentages).
9. Basic tests to verify model loading, freezing, and LoRA trainability.
10. Creation of essential documentation files.

## User Review Required

> [!IMPORTANT]
> The target model for this smoke test will be `gpt2` (or a similar lightweight model like `sshleifer/tiny-gpt2` as mentioned in the docs) to ensure it runs efficiently on the development machine. If you have a specific preference for the smoke test model, please let me know. 

## Open Questions

- Are there any specific version constraints for `torch`, `transformers`, or `peft` that differ from the standard latest stable releases (or the ones mentioned in the architecture doc like torch 2.2.x, transformers 4.40.x, peft 0.10.x)? I will use those unless specified otherwise.
- Are you okay with using `pytest` for the basic tests as mentioned in the tech stack?

## Proposed Changes

### Documentation

#### [NEW] [PROJECT_CONTEXT.md](file:///c:/Users/joshi/Desktop/EDI/member2_llm/docs/PROJECT_CONTEXT.md)
Summary of the overall project objective, Member 2 responsibility, current milestone, and out-of-scope components.

#### [NEW] [MEMBER_2_ROADMAP.md](file:///c:/Users/joshi/Desktop/EDI/member2_llm/docs/MEMBER_2_ROADMAP.md)
Detailed checklist for Day 1 to Day 4+ tasks.

#### [NEW] [TECHNICAL_DECISIONS.md](file:///c:/Users/joshi/Desktop/EDI/member2_llm/docs/TECHNICAL_DECISIONS.md)
Log for recording implementation decisions (e.g., model selection, LoRA rank).

#### [NEW] [TECH_STACK.md](file:///c:/Users/joshi/Desktop/EDI/member2_llm/docs/TECH_STACK.md)
Table of technologies used with versions and purposes.

#### [NEW] [BUILD_STATUS.md](file:///c:/Users/joshi/Desktop/EDI/member2_llm/docs/BUILD_STATUS.md)
Living document tracking milestones, test results, and known issues.

### Environment & Project Skeleton

#### [NEW] [requirements.txt](file:///c:/Users/joshi/Desktop/EDI/member2_llm/requirements.txt)
Dependencies: `torch`, `transformers`, `peft`, `pytest`, `pyyaml`.

#### [NEW] [configs/model.yaml](file:///c:/Users/joshi/Desktop/EDI/member2_llm/configs/model.yaml)
Configuration defining the model identifier (`gpt2` or `sshleifer/tiny-gpt2`) and LoRA parameters (rank, alpha, target modules).

### Model & LoRA Implementation

#### [NEW] [model/__init__.py](file:///c:/Users/joshi/Desktop/EDI/member2_llm/model/__init__.py)
Module export.

#### [NEW] [model/lora_config.py](file:///c:/Users/joshi/Desktop/EDI/member2_llm/model/lora_config.py)
Logic to read the LoRA configuration and create a `PeftConfig`.

#### [NEW] [model/model_manager.py](file:///c:/Users/joshi/Desktop/EDI/member2_llm/model/model_manager.py)
Functions/classes to load the tokenizer, load the causal language model, and apply the LoRA adapter.

#### [NEW] [model/parameter_utils.py](file:///c:/Users/joshi/Desktop/EDI/member2_llm/model/parameter_utils.py)
Functions to calculate total parameters, trainable parameters, and verify base parameters are frozen.

### Experiments & Tests

#### [NEW] [experiments/smoke_test.py](file:///c:/Users/joshi/Desktop/EDI/member2_llm/experiments/smoke_test.py)
A script that ties the implementation together. It will output the model load status, a simple generation response, and the parameter statistics as required.

#### [NEW] [tests/test_model_lora.py](file:///c:/Users/joshi/Desktop/EDI/member2_llm/tests/test_model_lora.py)
Unit tests using `pytest` to programmatically verify:
- Model and tokenizer load successfully.
- LoRA attaches correctly.
- Parameter counts are calculated accurately.
- Base model parameters are frozen and LoRA parameters are trainable.

*(Note: Other directories like `training`, `data`, `evaluation`, and `outputs` will be created with `__init__.py` or `.gitkeep` to fulfill the directory structure requirement, but core logic for those is out of scope for this task).*

## Verification Plan

### Automated Tests
- Run `pytest tests/test_model_lora.py` to ensure all programmatic verifications pass.

### Manual Verification
- Run `python experiments/smoke_test.py` and inspect the terminal output to ensure it matches the expected format:
  ```
  MODEL LOADED
  Tokenizer loaded

  Prompt: ...
  Response: ...

  LoRA ATTACHED
  Total parameters: ...
  Trainable parameters: ...
  Trainable percentage: ...
  Base parameters frozen: PASS
  LoRA parameters trainable: PASS
  ```
- Update `BUILD_STATUS.md` and `TECHNICAL_DECISIONS.md` post-execution with actual test results and parameter counts.
