# M6-B2 DPO Objective Results

**Status — PASS.** The response scorer and sigmoid DPO objective passed the focused CPU checks. The acquired preference subset contains 20 official training pairs and five official test pairs.

## Data acquisition

The source is MIT-licensed Anthropic HH-RLHF, `helpful-base`, at revision `09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa`. The publisher's compressed files are approximately 16.2 MB for train and 875 kB for test. HTTP range requests transferred **49,152 compressed bytes (48 KiB)** in total. The acquisition read only complete JSONL rows recovered from each compressed prefix. [Dataset card](https://huggingface.co/datasets/Anthropic/hh-rlhf) · [Pinned official files](https://huggingface.co/datasets/Anthropic/hh-rlhf/tree/09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa/helpful-base)

| Official split | Inclusive compressed range | Complete candidate rows | Retained pairs |
| --- | --- | ---: | ---: |
| `helpful-base/train.jsonl.gz` | 0–32,767 | 89 | 20 |
| `helpful-base/test.jsonl.gz` | 0–16,383 | 47 | 5 |

Selection used seed **42** to shuffle the complete rows from each prefix, processing train before test. The M6-B1 manager validated and normalized the records, and the selected test prompts are disjoint from the selected train prompts. Selection is deterministic within those prefixes. The [local subset](../data/preferences/m6b2_hh_rlhf_subset.json) includes source row indices, range and hash metadata, and normalized conversational records.

## Objective and numerical checks

`response_sequence_log_probs` takes causal logits `[batch, sequence, vocabulary]`, integer labels, a response mask, and an optional attention mask. It shifts labels relative to logits, excludes prompt and padded positions and labels set to `-100`, then sums valid response-token log probabilities. Provide an attention mask for padded inputs. The function rejects any sequence with no valid targets.

`dpo_loss` accepts four per-sequence policy/reference vectors and defaults to `beta=0.1`. It detaches the reference vectors, computes the reward margin as chosen reward minus rejected reward, and averages `softplus(-margin)`. It returns the differentiable loss and detached scalar metrics. A pair is counted as correct when its margin is strictly positive.

| Check | Observed | Independent reference |
| --- | ---: | ---: |
| Identical policy and reference | 0.6931471805599453 | `ln(2) = 0.6931471805599453` |
| Two examples, `beta=0.2`, margins 0.2 and −0.4 | 0.7555770608907723 | `[log1p(exp(−0.2)) + log1p(exp(0.4))] / 2 = 0.7555770608907723` |
| One valid next-token target with probability 0.75 | −0.28768207245178085 | `ln(0.75) = −0.2876820724517809` |

The two-example run reported mean chosen reward **0.1**, rejected reward **0.2**, margin **−0.1**, and preference accuracy **0.5**. Chosen policy gradients were negative and rejected policy gradients were positive. Reference gradients were absent. Tests also verified opposite loss movement when chosen or rejected probability rises, finite extreme-margin results, summed multi-token scores, and malformed-input rejection.

## Verification and M6-B3 handoff

**52 focused tests passed in 25.18s** — 29 M6-B2 cases and 23 M6-B1 cases. No model weights were loaded and no training or full regression suite ran.

There is no known blocker in the subset or objective. M6-B3 still needs end-to-end tokenization, response-mask construction, reference scoring, and a bounded CPU training smoke run. The five held-out pairs are suitable for a smoke check rather than a general performance estimate.
