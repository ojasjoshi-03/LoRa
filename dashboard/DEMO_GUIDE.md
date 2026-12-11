# FedAlign faculty demonstration

## Start locally

Use a Windows PowerShell terminal with Node.js 22 and Python 3.11. Set up the dashboard with `npm.cmd ci` and install `requirements.lock` into the dashboard `.venv` once if needed. Build with `npm.cmd run build`. Then use the documented local startup:

```powershell
cd C:\Users\joshi\Desktop\EDI\dashboard
.\start.ps1
```

Open [FedAlign](http://127.0.0.1:8765/) and check [API readiness](http://127.0.0.1:8765/api/health). Keep the startup terminal open. End active jobs before stopping the dashboard with Ctrl+C, then start it again from the same directory. The first setup needs the pinned packages or a populated package cache. After setup, the recorded demo uses checked-out evidence, local assets and the localhost API.

The compression workbench and synthetic jobs require the existing pinned `member2_llm\venv` at that exact repo-relative location. Clipping, noise and masking require local NumPy and the sibling Member 3 checkout containing `e05f498de2dca5c4a3920a74bfef76cf9e9691ed`. The synthetic runner also needs the sibling Member 1 checkout containing `747faa88505ba9a163adb7ed6eeeb0782b70fc45`. These source checks read local Git objects. Have the necessary environments and commits in place before going offline. [Dependency and evidence setup](README.md)

## Open with the problem

Centralized alignment often pools preference examples. Federated training instead assigns optimization to clients and exchanges updates. LoRA keeps base weights frozen while the clients train small adapters. Repeated adapter transfers still consume bytes, so FedAlign selects compression tiers by update magnitude. The accepted model experiment uses logical clients in one process. It demonstrates the update protocol and measured bytes without establishing institutional isolation or cryptographic privacy.

## Walk through the evidence

1. **Command Center.** Introduce the project and the matched DPO payload reduction. Switch to Presentation mode for projection.
2. **Alignment Playground.** Choose Compare model responses. The 96-token notebook example compares Original M2 SFT with M7 DPO adaptive. The DPO answer introduces paper mache and scrapbooks. Both outputs reach the token limit.
3. **FP32 vs adaptive.** Show exact decoded text agreement in each of the three tested prompts. Relate this to the separate M7 training measurement of 77.93% fewer serialized bytes. Switch to Unit conversion and show the wrong answers alongside the correct 0.75 litres.
4. **Institution scenario.** Follow the Command Center link. The two organizations and their preferences are illustrative. Client counts and weights come from the selected recorded run.
5. **Federation Explorer.** Select a client and its recorded round. Explain assigned versus processed examples, then choose Weighted aggregation to see how normalized weights produce the delta added to the global adapter.
6. **Alignment Laboratory.** Use the LoRA, SFT and DPO tabs. Explain frozen base weights and trainable adapters. Compare baseline and final evaluation. The two DPO losses increased and both final reward margins were negative, even though strict preference accuracy was 2/5 in both runs.
7. **Compression Laboratory.** Trace FP32 values through Frobenius norms, median tier selection, pruning where applicable, INT8, serialization and reconstruction. Compute the small synthetic example below in its separate workbench.
8. **Privacy Laboratory.** Compare clipping and weighted masking or sample noise. The accepted model runs had DP and masking disabled. The workbench is controlled and the Gaussian accountant reports conditional ideal bounds.
9. **Experiment Studio.** Select Lightweight execution and the synthetic FP32 profile. Run preflight and launch only if ready. The bounded loop emits actual transport events with zero optimizer steps. If host resources block launch, replay a local synthetic record if one is available, or show the archived M7 replay and explain the resource gate.
10. **Evidence Vault.** Follow Open registered evidence after a completed synthetic job. Show the approved downloads and the separately recorded 24-token and 96-token exports.
11. **Synopsis objectives.** Return to Command Center and expand the matrix. Highlight the in-process scope of alignment and LoRA, the payload boundary for compression, and the partial secure aggregation objective.
12. **Conclusion.** Confirm that adapter updates and both DPO transports worked, with a smaller measured payload for adaptive transport and identical text on the three tested prompts. Generalization and model equivalence remain unestablished. [Measured acceptance](M8_FINAL_SYSTEM_ACCEPTANCE.md)

## Tested synthetic inputs

| Workbench | Input | Expected observation |
| --- | --- | --- |
| Adaptive codec | Two lines `3, -4, 2, 1` and `0.3, -0.02, 0.1, 0.01`, pruning fraction `0.5` | Two tiers, actual bundle lengths and reconstructed tensors. Small bundles can be dominated by headers. |
| Clipping | Vector `3, 4` and bound `2` | Norm 5 becomes 2, with output approximately `[1.2, 1.6]`. |
| Weighted masking | Two lines `1, 3` and `3, 5`, weights `1, 3`, masks on | Aggregate approximately `[2.5, 4.5]` before and after numerical cancellation. |
| Gaussian noise | Vector `0, 0, 0`, bound `2`, multiplier `0.5`, seed `42` | Expected standard deviation 1. The small sample statistics are observations of that draw. |

## Faculty questions

- **Why DPO and LoRA?** DPO optimizes pairwise preferences directly against a frozen reference. It avoids the separate reward model and rollout loop used in PPO-based RLHF. LoRA changes a small adapter and leaves the base parameters frozen.
- **What is DeltaLoRA and why weight it?** It is the local adapter minus the starting global adapter. Weighted FedAvg adds the normalized weighted mean of client deltas to the starting adapter. The assigned aggregation weights can differ from the examples actually processed.
- **Why can adaptive and FP32 produce identical text?** Different updates can still preserve the same greedy token choices for these prompts. Exact observed response agreement leaves statistical equivalence unverified.
- **Why did DPO loss increase?** The measured held-out objective worsened after these runs. A dataset of five held-out pairs cannot establish a cause or a general trend.
- **What did compression measure?** Serialized training-update bytes at the transport boundary. Throughput, latency and network costs require network measurements.
- **What does the privacy demo prove?** It checks clipping, noise and weighted numerical cancellation in a controlled setting. Secure aggregation still needs authenticated client key establishment, coordinator isolation, protected transport and dropout handling.
- **Why is the Playground genuine while local inference is unavailable?** It reads verified continuations generated by the four pinned adapters on Colab. The local host’s resources cannot support the validated FP32 path. A resource preflight can block actual-model launch without affecting the recordings.

## Troubleshoot

| Symptom | Action |
| --- | --- |
| Startup fails | Check Python, the dashboard requirements, Node and installed npm dependencies. Rebuild with `npm.cmd run build`. |
| Page opened from a file | Open `http://127.0.0.1:8765/` so the API and frontend use the same origin. |
| Port 8765 is busy | Use the already running FedAlign instance if healthy. Otherwise close the process you started before starting another instance. |
| Inference is missing or rejected | Check the two files under `member2_llm/outputs/metrics/` and the adapter digests. Restore the approved exports unchanged. The API displays validation issues. |
| Cancel disappears | Check the terminal state. A completed job is no longer cancellable and its evidence stays available. |
| Model preflight is blocked | Read the blockers and use recorded evidence. Keep the resource gate enabled. |
| Internet is unavailable | Use the already installed local dashboard and recorded evidence. Optional package downloads and acquiring a fresh cloud checkpoint require connectivity. |
| Live inference is unavailable | Use the recorded 24-token or 96-token comparisons and their provenance. |
