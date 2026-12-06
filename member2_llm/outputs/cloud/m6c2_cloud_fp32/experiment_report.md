# M6-C2 Federated TinyLlama DPO

**PASS** — fp32
Recorded completed optimizer steps: 4.

| Round | Held-out DPO loss | Chosen reward | Rejected reward | Margin | Accuracy | Ties |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.693147181 | 0 | 0 | 0 | 0 | 5 |
| 1 | 0.698554238 | 0.0562528229 | 0.0652706909 | -0.00901786804 | 0.4 | 0 |
| 2 | 0.712827322 | 0.0776842499 | 0.115346413 | -0.0376621628 | 0.2 | 0 |

Measured serialized uplink: 18067456 bytes.
Same-update FP32-to-wire ratio: 1x.
The recorded base digest and frozen reference scores matched. The final adapter passed schema v1.

See measured_metrics.json and progress.jsonl for recorded details.
