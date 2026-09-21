# Project Context

## Overall Project Objective
The overall project aims to create a privacy-preserving federated framework for decentralized LLM alignment. Raw client data must remain local, and only model parameters (LoRA deltas) are transmitted. The pipeline integrates Federated Learning, Parameter-Efficient Fine-Tuning (PEFT/LoRA), Direct Preference Optimization (DPO), and Privacy Mechanisms.

## Member 2 Responsibility
MEMBER 2 is responsible for:
- Hugging Face model loading
- Tokenizer initialization
- Lightweight LLM inference
- LoRA / PEFT attachment
- Local SFT and DPO training
- LoRA adapter extraction and parameter serialization
- Computing LoRA delta
- Evaluation metrics
- Clean federation-ready interface

## Current Milestone (M1)
**M1 — LLM + LoRA Foundation**
Objective: Independently prove that the local LLM and LoRA component works before integrating it with Flower (the federated learning framework).

## Out-of-Scope Components for M1
- Flower networking
- FedAvg and Secure Aggregation
- Differential privacy
- Adaptive compression
- Dashboard and multi-machine deployment
- SFT and DPO training loops
