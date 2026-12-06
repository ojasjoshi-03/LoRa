# M6-C1 Lightweight Federated DPO

**PASS — both Flower transport modes completed two rounds with two clients and one local DPO optimizer step per client per round.**

## Protocol

The experiment uses cached `sshleifer/tiny-gpt2` in FP32 on CPU, rank-8 LoRA, beta 0.1, seed 42, batch size one preference pair, and a 128-token cap. Each of two clients takes one local AdamW step per round for two rounds. The clients start every round from the same incoming global adapter. The optimizer state is reset before each local step. Client weights are their retained shard sizes, with one pair sampled per step.

Both transport modes run sequentially on the same physical model instance, starting from identical adapter tensors. The initial policy supplies one immutable cache of detached DPO reference scores. The simulator checks its digest at the client boundary and re-scores the same pairs with the initial adapter to verify reference integrity. The base-parameter digest is checked after each run.

The existing Flower proxy, adapter schema, privacy pass-through, and delta strategy handle transport. For each round, an independent float64 NumPy weighted average of the received deltas checks the applied global update. In adaptive mode the independent average uses the decoded payloads, so its error measures aggregation accuracy separately from codec loss. Uplink sizes count the actual serialized Flower tensor payloads.

The official held-out preference pairs are scored at rounds 0, 1, and 2. Preference accuracy counts a strictly positive reward margin. Ties score zero.

## Measured results

The run used model revision `5f91d94bd9cd7190a9f3216ff93cd1dd95f2c7be` and the validated M6-B2 HH-RLHF subset. All 20 training records tokenized successfully. Client shard weights were 8 and 12. Client 0 trained on official train rows 56 and 66, and client 1 on train rows 15 and 67. The five official test pairs had disjoint prompts. Source row numbers are relative to their official split. Both modes used the same four-tensor, 128-parameter LoRA schema and exactly the same nine-pair reference cache.

| Mode | Round | Uplink bytes | Aggregate delta L2 | Max global error vs. float64 reference | Held-out DPO loss | Preference accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both | 0 | — | — | — | 0.693147180560 | 0/5 |
| FP32 | 1 | 2,048 | 0.003005246 | 5.821e-11 | 0.693144395851 | 4/5 |
| FP32 | 2 | 2,048 | 0.007831834 | 2.384e-08 | 0.693137606208 | 3/5 |
| Adaptive | 1 | 2,438 | 0.003007272 | 5.239e-11 | 0.693144395851 | 4/5 |
| Adaptive | 2 | 2,573 | 0.006591214 | 2.980e-08 | 0.693138216542 | 3/5 |

- **FP32** — 4,096 uplink bytes across both rounds, final global update L2 norm **0.009482909**, and runtime **8.380 s**.
- **Adaptive** — 5,011 uplink bytes, final global update L2 norm **0.008488882**, and runtime **8.062 s**. The adaptive bundle was **22.34% larger** than the actual FP32 wire payload for this tiny adapter. Bundle metadata dominates this scale.
- **Integrity** — all eight local steps had finite positive gradient norms and nonzero deltas. Each client's received-adapter hash matched its round's global adapter, and the next round started from the previous aggregate. The frozen base hash was unchanged. Exact initial-policy re-scoring matched all nine cached reference pairs in both modes.

The held-out results describe five examples in a functional smoke test. The payload sizes cover the in-process Flower tensor messages.

## Validation and remaining work

`15 passed, 3 warnings in 96.00s` for the focused M6-C1, adaptive transport, and local DPO suites. The new tests check an analytically known unequal-weight round, rejection of incomplete rounds, the existing SFT dispatch contract, and real PEFT DPO steps under both transports. The warnings were the expected GPT-2 PEFT Conv1D adjustment and the synthetic model's vocabulary-config fallback.

The tests finished before the measured run began. At launch the Windows laptop had **2.46 GiB** available RAM, **51.15 GiB** free disk, and no other Python process. The measured run used one CPU worker thread and one cached tiny GPT-2 model. [Measured JSON](../outputs/metrics/m6c1_federated_dpo.json)

There is no known blocker for the in-process M6-C1 checkpoint. Multi-process transport and client-local reference scoring on separate hosts remain unverified. A larger-adapter federated DPO run is needed to measure bandwidth savings and held-out behavior beyond this smoke test.
