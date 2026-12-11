# M8-B2 manual UAT corrections

**PASS for M8-B2.** Chrome verified the changed controls, the operational cancellation workflow and all seven routes. The earlier manual cancellation failure could not be reproduced as a termination defect. The old control was below the launch form and its error path did not immediately refresh state when completion raced with cancellation.

| Finding | Correction | Verification |
| --- | --- | --- |
| Cancellation | Sticky current-job controls, explicit requested and confirmed states, stale-poll protection and a worker-outcome guard. A late request refreshes the canonical job state. | Chrome cancelled `studio-b1e473fb6f99457a899be3a9f535e2a9`. The API confirmed exit, no approved run was registered, and `studio-81806c2f729b416396123f5a4e8b50cd` then completed. Cancelling that completed job returned 409 and preserved its state. |
| Compression source separation | The recorded section accepts only the matched actual-model DPO pair. The distinct synthetic region calls the existing CPU codec and explains bundle overhead. | Two actual synthetic inputs yielded different tensor trace values. The recorded table and chart, Command Center result and inference records remained equal. |
| Graph discoverability | Visible zoom buttons, reset, pan instructions, focusable canvas, graph selection and a recorded-round selector. | Chrome checked zoom in and out, drag, reset, client selection and round changes. An isolated extra client appeared dynamically. |
| Federation educational value | Seven guided stages describe input, operation, output and purpose, with node and connection emphasis. Weighted deltas and the updated adapter are explained together. | Chrome opened weighted aggregation and verified the highlighted connection. The numeric illustration and client allocations were checked independently. |
| Unavailable processed examples | The detail and table share one selector and preserve the only three evidence cases. | `sft-fp32--recovery-1` has no completed training round and is unavailable. `sft-fp32--recovery-2` already records one per client and displays those counts. The original `studio-a3677ada32a44b0697bd2b39c08542c6` job was synthetic transport-only, so processed examples are not applicable. A browser-only extra client with a missing field stayed unavailable. |
| Adaptive pipeline | Branch diagram uses the actual median Frobenius threshold, INT8 high tier and magnitude pruning plus INT8 below the median. The selected tensor shows returned intermediates. | Chrome selected stages and tensor traces. The codec reports total bundle bytes and does not supply per-tensor serialized byte counts. |

The DPO client table derives assigned counts 8 and 12, one processed pair each and normalized aggregation weights 40% and 60% from validated evidence. Successful SFT derives 5 and 5, one processed example each and weights 50% and 50%. Aggregation uses the weighted mean of decoded deltas and adds it to the starting global adapter. The displayed scalar illustration is conceptual.

## Presentation and information hierarchy

- Command Center leads with model responses, the institution scenario, the measured payload result and the matched inference finding. The portfolio and capability listings expand on request.
- Federation Explorer keeps allocation, topology and guided stages together. The run picker is available in research and presentation modes.
- Alignment Laboratory puts the Playground tab first and discloses tensor schema details on request. The M8-B1 layout and inference studies are preserved.
- Compression Laboratory separates recorded statistics from the conceptual pipeline and synthetic workbench. The transport table and selected-tensor branch details are expandable.
- Privacy Laboratory presents actual-run DP and masking states and the essential limitations up front. Run tables and fixture diagnostics expand on request.
- Experiment Studio exposes the current job near launch, while the configuration and event ledger are inspectable on request. Recorded replay remains a separate mode.
- Evidence Vault keeps search, filters, source, latest loss and payload visible. Hashes, revisions and environment remain in research details.

Presentation mode uses larger graph, codec and demonstration controls while keeping the selected run and scientific caveats available. Chrome checked the presentation and light theme at projection size, the laptop layout, Command Center node and experiment selection, both recorded rounds in a synthetic run, Gaussian noise parameter changes, controlled fixture details, recorded replay, and Vault search and filters.

## Verification and captures

- `python -B -m unittest discover -s tests -q` passed 21 tests.
- `node --experimental-strip-types --test tests/response-diff.mjs tests/federation-evidence.mjs` passed 4 tests.
- `npm.cmd run build` passed.
- `node tests/m8-b2-browser.mjs` passed, including a real bounded cancellation, another completed synthetic job and the M8-B1 Playground regression. No unexpected browser console errors.
- `node tests/m8-b2-topology.mjs` passed the isolated variable-roster and missing-count check.

All 15 live captures are under `screenshots/m8-b2/`, numbered 01 through 15. The 24-token and 96-token exports retain SHA-256 values `5e30ab4f3e4e8e3c1c7d74409455af75f41f564ba13379df9a9c5e78a22c3dd7` and `ad49fb57846915509d3b561d684b70af8496a0f981ab27cbc8f0d050fce416fd`.

M8-FREEZE still needs final user acceptance, final demonstration documentation and a Git checkpoint. Local live inference and actual-model dashboard execution remain unverified or unavailable. Numerical masking and conditional ideal accounting retain their documented limitations. [Comparative inference findings](M8-B1-IMPLEMENTATION.md)
