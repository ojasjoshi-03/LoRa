# Privacy release contract

## Scope

M7-4A enables controlled synthetic fixtures through an explicit Python injection into the unified experiment runner. Production SFT and DPO continue to reject active privacy and masking configuration. The fixture uses Member 3's clipping and Gaussian-noise mechanisms, full-roster weighted additive masking, and numeric gzip codec. The runner labels its telemetry `synthetic`. Epsilon and delta are unavailable.

## Privacy unit and release boundaries

The candidate unit is one client's complete named LoRA delta in a round. Clipping applies to the concatenated tensors before noise, weighting or masking. It bounds the client update's L2 norm by `C`, subject to floating-point rounding. The mechanism does not clip examples or establish example-level privacy.

| Release boundary | Candidate adjacency and sensitivity |
| --- | --- |
| Individual clipped client update observable by the receiver | Replace one clipped vector with another. L2 sensitivity is at most `2C`. Add/remove relative to a fixed slot set to zero has vector sensitivity `C`, and requires an observation model that does not disclose participation. |
| Unweighted sum | Add/remove contributes at most `C`. Replace-one contributes at most `2C`. |
| Weighted numerator with fixed public roster and weights | Replace client `i`'s clipped vector. Sensitivity is at most `2 w_i C`, with worst case `2 max_i(w_i) C`. |
| Weighted mean with fixed public denominator `W = sum_i(w_i)` | Replace-one sensitivity is at most `2 max_i(w_i) C / W`. For weights 8 and 12 the bound is `1.2C`. Removing a client and recomputing the denominator is a different mechanism. |

Assigned aggregation weights and the roster are public constants in the fixture. Processed examples or preference pairs are tracked separately. Data-dependent weights, private attendance, a changing denominator and a release of per-client records require separate analysis. No sampling amplification is assumed for a full roster.

## Gaussian mechanism and composition

Member 3 adds independent coordinate-wise Gaussian noise to each clipped client vector with nominal standard deviation `s = noise_multiplier × C`. With independent client noise of common scale `s` and fixed public weights, the ideal weighted mean has coordinate-wise standard deviation `s × sqrt(sum_i(w_i²)) / W`. This expression describes a mean-only observation. If a receiver can inspect individual contributions, calibrate and account for that observed release directly. Both analyses must state the adjacency, mechanism, release surface and trusted parties.

For any future claimed guarantee, derive the appropriate noise calibration and validate an accountant for every observable release and every participating round, including retry and failure behavior. Treat data-dependent clipping, pruning, and payload sizes as releases unless a valid post-processing argument applies. Adaptive compression could be post-processing of a valid DP release if every transmitted value and side channel uses only the processed update and allowed public context. M7-4A rejects adaptive compression with either controlled mechanism.

Fixture generators derive separate client, round and mechanism streams from one fixture entropy source. A fixed seed is for labeled reproducibility only. Seed material and generator state are never released. The fixture does not validate a production randomness, calibration or accounting scheme.

## Masking, operations and trust

The synthetic fixture binds each payload to run ID, round, client identity, schema digest and assigned weight. It uses a full roster and aborts on incomplete or repeated submissions. The client sends `w_i × processed_delta_i + mask_i` using a lossless numeric encoding. The receiver sums the numerators and divides by `W` once. The existing unmasked reducer continues to receive unweighted deltas. Neither INT8 quantization nor pruning may follow mask application.

Masks are generated centrally. The fixture can inspect every mask and original processed delta to verify arithmetic. This provides evidence of numerical cancellation. It provides no cryptographic masking guarantees, authenticated transport, key agreement, collusion protection or dropout recovery. Header equality checks detect a mismatched fixture context. They do not authenticate a sender.

## Telemetry

Release synthetic provenance, pipeline flags, public roster and assigned counts, completed step counts, synthetic centralized evaluation, elapsed time and aggregate serialized payload bytes in the controlled fixture. Keep local loss, sparsity, per-client payload details and arithmetic reference diagnostics out of controlled telemetry. Leave the original byte count and compression ratio null for masked traffic unless a separate compatible baseline is explicitly collected. Exclude raw examples, prompts, responses, per-client updates, masked numerators, masks, seed material and internal error details. An actual-model privacy run would need a separate release decision even for currently allowed synthetic fields.
