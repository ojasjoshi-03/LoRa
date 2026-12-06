# M7-1 Recorded Experiment Adapter

**PASS for recorded replay.** Both imported M6-C2 runs were converted into separate schema-v1.0 JSONL streams and summaries. Live orchestration, dashboard integration, and active privacy remain separate work.

## What the bridge uses

The bridge calls Member 1's original event builder, validator, JSONL writer, and summary writer. It reads only the Git blob from `747faa88505ba9a163adb7ed6eeeb0782b70fc45` and checks SHA-256 `69548f890c2c475d1f966ad521cde0050f343756c70b32d196bd97b4e7b4e4a5` before executing that standard-library module. Member 1's experiment config currently validates synthetic mode, and its runner starts Flower. The recorded bridge leaves both outside execution and reuses the captured M6-C2 resolved plan. [Pinned upstream telemetry](https://github.com/Jkapil-dev/federated-learning-engine/blob/747faa88505ba9a163adb7ed6eeeb0782b70fc45/experiments/telemetry.py)

The unchanged upstream validator accepts the `extensions.m7_recorded_v1` object. The bridge constructs its fields from an allowlisted mapping and rejects forbidden sensitive keys recursively. The output retains evidence paths and digests, with no prompts, responses, raw tensor payloads, masks, or noise seeds. Replay is marked `recorded`; the origin is separately marked `measured_model`.

## Verified replay totals

| Mode | Completed rounds | Optimizer steps | FP32-equivalent bytes | Transmitted bytes | Ratio | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 2 | 4 | 18,067,456 | 18,067,456 | 1.0× | 0% |
| Adaptive | 2 | 4 | 18,067,456 | 3,987,604 | 4.53090527545× | 77.9293554112% |

Each stream contains one separate baseline event and two completed-round events. The baseline has five ties, zero optimizer steps, and null training loss, wire measurements and round time. The measured optimizer counts were checked against unique journal steps per client and round, and then against the original eight-step Colab summary. Both privacy flags are false. The resulting data represents recorded in-process serialized uplink.

| Round-2 metric | FP32 | Adaptive |
| --- | ---: | ---: |
| Shard-weighted client pre-step DPO loss | 0.711453116975 | 0.711072546537 |
| Global held-out DPO loss | 0.712827322215 | 0.717185530207 |

The source losses retain the distinction between client training and global held-out evaluation. Each client processed one pair per round even though its aggregation weight was the assigned shard size of 8 or 12. The held-out loss increased in both source runs.

## Artifacts and verification

- FP32 — [events.jsonl](../outputs/telemetry/m6c2-fp32-recorded/events.jsonl), [summary.json](../outputs/telemetry/m6c2-fp32-recorded/summary.json)
- Adaptive — [events.jsonl](../outputs/telemetry/m6c2-adaptive-recorded/events.jsonl), [summary.json](../outputs/telemetry/m6c2-adaptive-recorded/summary.json)

**11 focused tests passed in 0.49 s.** Coverage includes unchanged-validator compatibility, exact wire metrics, deterministic writes, baseline and ties, nulls, duplicate rejection, failed and incomplete runs, and privacy flags. Model loading and training were outside this verification.

## Reproduce from a fresh clone

Use Git and Python 3.11, the version used for verification. The replay uses only the Python standard library. It reads the pinned Member 1 Git object directly, so the teammate checkout's active branch and installed dependencies are irrelevant.

From the parent EDI checkout, ensure it contains this M7-1 checkpoint and clone Member 1 next to `member2_llm` if the checkout is absent. Validate the exact telemetry object before running replay:

```powershell
git clone https://github.com/Jkapil-dev/federated-learning-engine.git federated-learning-engine
git -C federated-learning-engine cat-file -e '747faa88505ba9a163adb7ed6eeeb0782b70fc45:experiments/telemetry.py'
Set-Location member2_llm
python -B -m experiments.replay_m6c2 --output-root outputs/telemetry_recheck
```

If an existing shallow clone lacks the object, fetch the pinned commit in that clone with `git -C federated-learning-engine fetch --no-tags origin 747faa88505ba9a163adb7ed6eeeb0782b70fc45`. Use `--member1-repo <path>` when the clone is elsewhere, and use a fresh output directory. Replay validates the blob hash internally. Repeated runs produce the same event values, and byte comparisons on the same platform include its line endings.

There is no known blocker for review of this replay checkpoint. Next integration work requires a live boundary review and a consumer that renders the recorded streams with their provenance and null values intact.
