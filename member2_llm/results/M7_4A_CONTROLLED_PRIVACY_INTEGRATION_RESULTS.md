# M7-4A controlled privacy integration

The controlled path accepts canonical named updates from an injected backend after its local-minus-global subtraction. The public SFT and DPO CLI profiles still reject active privacy flags. No model weights or model execution were required.

## Reproduction

Use the existing Member 2 virtual environment from `member2_llm`. The local Git object stores for Member 1 and Member 3 must contain `747faa88505ba9a163adb7ed6eeeb0782b70fc45` and `e05f498de2dca5c4a3920a74bfef76cf9e9691ed`, respectively. If needed, fetch the Member 3 `privacy-preservation` branch into its separate checkout. The parent does not need a worktree at that revision or a shared Git ancestor.

```powershell
git -C ../privacy-preservation-model fetch origin privacy-preservation
git -C ../privacy-preservation-model cat-file -t e05f498de2dca5c4a3920a74bfef76cf9e9691ed
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
.\venv\Scripts\python.exe -B -m pytest -p no:cacheprovider -q -s tests/test_m7_controlled_privacy.py tests/test_m7_unified_experiment.py tests/test_m7_recorded_replay.py
```

`run_experiment(..., backends=..., fixture_privacy=FixturePrivacy(...), member3_repo=...)` takes an optional Member 3 Git repository path. The default is the sibling `privacy-preservation-model` checkout. The injected backend receives the validated config, evidence callback and privacy session. Synthetic rounds use `begin_round`; call `process_delta` for unmasked updates and submit them to the original weighted reducer, or call `encode_masked` and `complete_masked` for the distinct lossless route. Fixture completion is tied to the session's verified round and schema. Masked telemetry also checks the emitted byte count against the actual submissions.

Member 3's six numerical and codec modules are attributed to [techlead2028/privacy-preservation-model](https://github.com/techlead2028/privacy-preservation-model). The boundary resolves the exact Git commit and checks each raw blob's SHA-256 before execution. Intra-package imports resolve privately without importing the public `privacy` package or historical Flower modules. The loader supplies an inert type for the upstream NumPy-only `torch.Generator` check. NumPy draws all fixture noise, and no upstream source is edited.

## Precision and transport

The fixture accepts only finite arrays in schema-v1 lexical order with exact FP32 dtype and shape. It snapshots the input state and returns independent arrays. The masked path widens to FP64 before multiplying by the assigned weight, generates FP64 masks, and uses Member 3's sum-and-divide reducer after lossless decoding. It checks run, client, round, schema digest and weight through the Flower header. Failed finalization seals the batch and leaves the last accepted adapter intact. The dedicated Flower payload type is rejected by the original FP32 decoder.

The two-client fixture caps each assigned weight at `2^20`, each mask component at `100`, each transmitted numerator component at `2^100`, and uncompressed codec data at 16 MiB. These bounds keep the FP64 reconstruction and sum away from overflow. A trusted reference checks mask removal, the aggregate and the effective change in the candidate. The per-coordinate tolerance is two FP32 epsilons, about `2.38419e-7` relative, with no absolute floor and exact zero required for an expected zero. This allows a conservative margin over one normal FP32 rounding and rejects coordinates lost through cancellation, subnormal rounding, or a change too small to affect the existing global value. It is an acceptance check against a trusted reference, not a guarantee that every FP32 input or FP64 sum will pass.

## Measured verification

- **69 passed in 41.75s**, including 34 new cases and the 35 existing M7-2A and M7-1 cases. Available RAM was 2.882 GiB before the final run, 2.730 GiB after importing the test libraries and 2.485 GiB afterward. Test execution was sequential and used one Torch worker thread.
- One two-tensor update clipped from L2 norm **13 to 6.5**. Four 50,000-coordinate streams at expected σ **0.5** measured standard deviations of **0.50162494, 0.49881503, 0.49845445 and 0.49913934**. The maximum absolute pairwise correlation was **0.00468957**.
- With assigned weights **8 and 12**, the independent mean was **[-1.8, 5.2, 3.6]**. Maximum absolute error was **2.86102e-7** for the existing FP32 reducer and **1.90735e-7** for lossless masking. Clipping and noise before masking matched its own independent reference within **9.53674e-8**.
- Total serialized Flower tensor bytes were **536** for the ordinary FP32 path and **595** for masking. The masked submissions contained **146 + 151** and **147 + 151** header/body bytes. The corresponding Flower `Parameters` protobuf messages were **336** and **337** bytes. These measurements exclude other RPC fields and physical network traffic. This small masked fixture increased tensor bytes by **11.01%**.
- The FP64 masking path preserved `1e-9` as **9.99999971718e-10** in FP32 and rejected `1e-30`. Missing, duplicate and unexpected clients left the accepted adapter intact. Malformed envelopes, wrong identity bindings, invalid shapes and dtypes, nonfinite values, and range or FP32 candidate overflow were rejected. Disabled processing preserved signed-zero bytes and did not alias inputs.
- The original SFT adapter header alone confirmed **88 FP32 tensors**, **1,126,400 parameters** and **22** `v_proj.lora_B` tensors of shape **(256, 8)**. The tests exercised real Flower parameter conversion and protobuf serialization in process. They did not open model tensor data, run a Flower server, or execute training.

## Acceptance boundary

| Mode | Status |
| --- | --- |
| FP32 and adaptive compression with active privacy disabled | Existing production modes. M7-2A and M7-1 focused compatibility included here. |
| Clipping/noise, full-roster lossless masking, and clipping/noise before lossless masking | Controlled fixtures only. |
| Nonlinear lossy compression with either controlled mechanism | Rejected at configuration. Masked payloads are not ordinary FP32 deltas. |
| Formal DP, cryptographic aggregation, active privacy for real SFT/DPO | Unverified and disabled. |

The next cloud acceptance step is a controlled fixture replay in the target runtime. A real-model masked experiment still needs full-schema precision and memory sizing, including noise and masks at realistic scales and acceptance without a fixture oracle. A real DP release additionally needs a selected adjacency and observation model, reviewed telemetry and side channels, validated noise calibration and round accounting. No model training has been authorized or attempted for this milestone. [Privacy release contract](../../docs/PRIVACY_RELEASE_CONTRACT.md)
