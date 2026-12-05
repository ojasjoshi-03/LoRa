# M6-B4 Cloud Execution Report

**PASS**

One measured FP32 optimizer step completed with one HH-RLHF preference pair.

| Split | DPO loss before | DPO loss after | Reward margin after |
| --- | ---: | ---: | ---: |
| train | 0.693147181 | 0.086208725 | 2.40756989 |
| held_out | 0.693147181 | 0.737673162 | -0.0871536255 |

- LoRA update L2 norm: 1.05940776
- LoRA gradient L2 norm: 11.8901824
- Changed tensors: 88 of 88
- Trainable parameters: 1126400
- The frozen base digest and initial-policy reference scores matched exactly.
- The bundled adapter is the measured DPO output from this run.

See `measured_metrics.json` for recorded settings and measurements.
