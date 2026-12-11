# M8-B1 comparative inference

The Alignment Playground opens on the validated 96-token study, notebook reuse, and Original M2 SFT versus M7 DPO adaptive. Prompt cards change both recorded continuations and their token counts. Before versus after and FP32 versus adaptive have fixed roles. Advanced mode allows any approved pair. The two-panel diff marks left-only and right-only text while preserving the original strings and paragraph breaks. Exact agreement has its own result state. Generation settings, hashes and timings are in expandable provenance.

| Approved Colab export | Responses | M2 / M7 SFT identical | M2 / DPO FP32 changed | M2 / DPO adaptive changed | DPO FP32 / adaptive identical |
| --- | ---: | ---: | ---: | ---: | ---: |
| 24-token cap | 12 | 3/3 | 1/3 | 1/3 | 3/3 |
| 96-token cap | 12 | 3/3 | 3/3 | 3/3 | 3/3 |

Both source files were already present under `member2_llm/outputs/metrics/` and matched the corresponding Downloads files byte for byte. The 24-token SHA-256 is `5e30ab4f3e4e8e3c1c7d74409455af75f41f564ba13379df9a9c5e78a22c3dd7`. The 96-token SHA-256 is `ad49fb57846915509d3b561d684b70af8496a0f981ab27cbc8f0d050fce416fd`. Separate allowlisted API registrations validate the pinned model, tokenizer, template, input tokens and adapter digests, strict greedy configurations, and each complete response matrix. The Evidence Vault downloads the original byte streams. The earlier M6-A studies remain available.

Reviewed observations attach to the exact 96-token export and the specific M2/DPO response pair. The DPO notebook response mentions paper mache and scrapbooks. Both notebook responses hit the token limit. The DPO bicycle response mentions pedestrians and crowds, and both answers exceed one sentence. On the conversion prompt, M2 SFT gives 10.5 litres and both DPO checkpoints give 525 litres. The correct answer is 0.75 litres. The browser checks the response hashes before displaying the review so mutated text receives neutral commentary.

The separate M7 training comparison recorded 9,033,728 FP32 bytes and 1,993,782 adaptive bytes, saving 7,039,946 serialized uplink bytes, or 77.9296% at 4.53095×. Both DPO training runs recorded 2/5 strict held-out preferences, and both held-out losses increased. FP32 and adaptive exact generated-text agreement is limited to this prompt set and these decoding settings. The results do not measure physical network performance, generalization or overall model equivalence. The inference exports add zero optimizer steps.

Command Center links directly to the response comparison and to the ten-stage institution walkthrough. The walkthrough uses the selected run’s logical roster, configuration and measurements, with illustrative organization names. Its final stage opens the Playground. The synopsis matrix links DPO/LoRA, compression, numerical masking and dashboard evidence to their respective views. Institutional isolation and cryptographic secure aggregation remain partial. Actual-model dashboard launch remains unverified.

The original M8-A supplement and runbook remain valid for the 24-token experiment. The 96-token export came from an isolated copy with the generation token cap changed to 96 and otherwise matching recorded model, tokenizer, prompts, checkpoints and decoding. The local Playground consumes both exports without GPU access. [Original supplement instructions](M8-A-DEMONSTRATION.md)

## Verification

- `python -B -m unittest discover -s tests -p test_inference.py -q` passed 5 tests.
- `node --experimental-strip-types --test tests/response-diff.mjs` passed 2 tests.
- `npm.cmd run build` passed.
- `node tests/m8-b1-browser.mjs` verifies the live app, downloads, comparison interactions, isolated response mutation, themes, projection and narrow layouts, and all seven routes. Actual captures are in `screenshots/m8-b1/`.
