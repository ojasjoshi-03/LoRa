"""Trusted synthetic fixture boundary for pinned Member 3 mechanisms."""

import hashlib
import json
from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np

from federated.member3_source import DEFAULT_REPO, load_member3_source


MASKED_TENSOR_TYPE = "m7.weighted-masked-numerator.v1"
MAX_CODEC_BYTES = 16 * 2**20  # Fits even an FP64 TinyLlama schema v1 update, plus metadata.
MAX_WEIGHT = 2**20
MAX_MASK = 100.0
MAX_NUMERATOR = float(2**100)
RELATIVE_TOLERANCE = 2 * np.finfo(np.float32).eps


@dataclass(frozen=True)
class FixturePrivacy:
    clipping_bound: float | None = None
    noise_multiplier: float | None = None
    masking: bool = False
    fixture_seed: int | None = None

    def __post_init__(self):
        if type(self.masking) is not bool:
            raise ValueError("Fixture masking must be boolean.")
        if self.clipping_bound is not None or self.noise_multiplier is not None:
            for value in (self.clipping_bound, self.noise_multiplier):
                if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
                    raise ValueError("Clipping and noise require an explicit positive bound and multiplier.")
        if self.fixture_seed is not None and (type(self.fixture_seed) is not int or self.fixture_seed < 0):
            raise ValueError("Fixture seed must be a nonnegative integer.")

    @property
    def noise_enabled(self):
        return self.clipping_bound is not None

    def validate_transport(self, transport):
        if transport not in ("fp32", "adaptive_bundle"):
            raise ValueError("Unsupported fixture transport.")
        if transport == "adaptive_bundle" and (self.masking or self.noise_enabled):
            raise ValueError("Controlled privacy requires lossless transport.")


def _validate_named(schema, update, dtype):
    if not isinstance(update, dict) or tuple(update) != schema.names:
        raise ValueError("Adapter names or lexical order do not match schema v1.")
    for tensor in schema.tensors:
        value = update[tensor.name]
        if not isinstance(value, np.ndarray) or value.dtype != dtype or value.shape != tensor.shape:
            raise ValueError("Adapter array shape or dtype does not match the payload contract.")
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite adapter tensor.")


def _compare(actual, reference):
    # Zero has no absolute allowance. Reject small values that collapse to zero
    # and use two FP32 epsilons as a relative envelope around one final cast.
    if not np.isfinite(actual).all() or not np.all(np.abs(actual - reference) <= RELATIVE_TOLERANCE * np.abs(reference)):
        raise ValueError("Masked arithmetic exceeded the supported precision envelope.")


class FixturePrivacySession:
    """Validate and audit updates in an injected synthetic backend only."""

    def __init__(self, config, options, member3_repo=DEFAULT_REPO):
        if not isinstance(options, FixturePrivacy):
            raise TypeError("Explicit fixture privacy settings are required.")
        options.validate_transport(config["transport"])
        self.options = options
        self.run_id = config["run_id"]
        self.roster = tuple(config["expected_roster"])
        self.weights = dict(config["aggregation_weights"])
        if (
            len(set(self.roster)) != 2 or len(self.roster) != 2 or set(self.weights) != set(self.roster)
            or any(type(weight) is not int or not 1 <= weight <= MAX_WEIGHT for weight in self.weights.values())
        ):
            raise ValueError("The controlled fixture requires two unique clients with bounded assigned weights.")
        self.round_count = config["rounds"]
        self.upstream = load_member3_source(member3_repo)
        self._entropy = np.random.SeedSequence(options.fixture_seed).entropy
        self._active = None
        self._completed = {}
        self._last_global = None
        self._manifest = None

    def begin_round(self, schema, round_num, global_adapter):
        if self._active is not None or type(round_num) is not int or not (
            round_num == len(self._completed) + 1 <= self.round_count
        ):
            raise ValueError("Privacy fixture rounds must run in order and only once.")
        _validate_named(schema, global_adapter, np.dtype("float32"))
        if self._manifest is not None and schema.to_manifest() != self._manifest:
            raise ValueError("The fixture schema cannot change between rounds.")
        if self._last_global is not None and any(
            global_adapter[name].tobytes() != self._last_global[name].tobytes() for name in schema.names
        ):
            raise ValueError("The next round must start from the last accepted global adapter.")
        self._active = _FixtureRound(self, schema, round_num, global_adapter)
        self._manifest = schema.to_manifest()
        return self._active

    def check_round(self, round_num, schema, row):
        recorded = self._completed.get(round_num)
        if recorded is None or recorded[0] != schema.to_manifest():
            raise ValueError("Missing controlled round verification for the declared schema.")
        if self.options.masking and row.get("uplink_payload_bytes") != recorded[1]:
            raise ValueError("Reported uplink differs from the serialized masked payloads.")


class _FixtureRound:
    def __init__(self, session, schema, number, global_adapter):
        self.session = session
        self.schema = schema
        self.number = number
        self._global = {name: array.copy() for name, array in global_adapter.items()}
        self._processed = {}
        self._sealed = False
        self._schema_hash = hashlib.sha256(
            json.dumps(schema.to_manifest(), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self._masks = ()
        if session.options.masking:
            fp64_schema = {name: np.zeros(value.shape, dtype=np.float64) for name, value in self._global.items()}
            seed = self._stream(1, 0).generate_state(1, dtype=np.uint64)[0]
            self._masks = session.upstream.aggregation.generate_canceling_masks(fp64_schema, 2, seed=int(seed))
            if any(np.any(np.abs(value) > MAX_MASK) or not np.isfinite(value).all()
                   for mask in self._masks for value in mask.values()):
                raise ValueError("Mask magnitude exceeded the controlled fixture envelope.")

    def _stream(self, domain, client_index):
        return np.random.SeedSequence(self.session._entropy, spawn_key=(self.number, domain, client_index))

    def process_delta(self, client, delta):
        """Accept a canonical client delta after the existing local-minus-global subtraction."""
        self._require_active()
        if client not in self.session.weights or client in self._processed:
            raise ValueError("Unexpected or duplicate client.")
        _validate_named(self.schema, delta, np.dtype("float32"))
        options = self.session.options
        result = {name: value.copy() for name, value in delta.items()}
        if options.noise_enabled:
            upstream = self.session.upstream.dp
            rng = np.random.default_rng(self._stream(0, self.session.roster.index(client)))
            with np.errstate(over="raise", invalid="raise"):
                result = upstream.apply_differential_privacy(
                    result, options.clipping_bound, options.noise_multiplier, generator=rng,
                )
        _validate_named(self.schema, result, np.dtype("float32"))
        self._processed[client] = {name: value.copy() for name, value in result.items()}
        return result

    def _binding(self, client):
        return json.dumps(
            {"client": client, "round": self.number, "run": self.session.run_id,
             "schema_sha256": self._schema_hash, "weight": self.session.weights[client]},
            sort_keys=True, separators=(",", ":"),
        ).encode()

    def _reference_numerator(self, client, name):
        return self._processed[client][name].astype(np.float64) * self.session.weights[client]

    def _check_numerator(self, client, numerator):
        _validate_named(self.schema, numerator, np.dtype("float64"))
        mask = self._masks[self.session.roster.index(client)]
        for name, value in numerator.items():
            if np.any(np.abs(value) > MAX_NUMERATOR):
                raise ValueError("Masked numerator magnitude exceeded the supported envelope.")
            _compare(value - mask[name], self._reference_numerator(client, name))

    def encode_masked(self, client, delta):
        if not self._masks:
            raise ValueError("Masking is disabled.")
        from flwr.common import Parameters

        processed = self.process_delta(client, delta)
        weighted = self.session.upstream.aggregation.mask_weighted_update(
            {name: value.astype(np.float64) for name, value in processed.items()},
            self.session.weights[client], self._masks[self.session.roster.index(client)],
        )
        self._check_numerator(client, weighted)
        payload = self.session.upstream.communication.prepare_payload(weighted, MAX_CODEC_BYTES)
        return Parameters(tensors=[self._binding(client), payload], tensor_type=MASKED_TENSOR_TYPE)

    def _require_active(self):
        if self.session._active is not self or self._sealed:
            raise ValueError("Privacy fixture round is no longer active.")

    def _require_roster(self, clients):
        if len(clients) != len(self.session.roster) or set(clients) != set(self.session.roster):
            raise ValueError("Expected every client exactly once.")

    def _publish(self, result, wire_bytes):
        self.session._completed[self.number] = (self.schema.to_manifest(), wire_bytes)
        self.session._last_global = {name: value.copy() for name, value in result.items()}
        self.session._active = None
        return result

    def complete_unmasked(self, aggregate):
        """Check the existing unmasked reducer's result before publishing fixture evidence."""
        self._require_active()
        self._sealed = True
        if self._masks:
            raise ValueError("Masked numerators require the lossless masked reducer.")
        self._require_roster(list(self._processed))
        _validate_named(self.schema, aggregate, np.dtype("float32"))
        for name, value in aggregate.items():
            first, second = self.session.roster
            left = self._reference_numerator(first, name)
            right = self._reference_numerator(second, name)
            weight = sum(self.session.weights.values())
            # The original FP32 reducer rounds each term and then the sum.
            tolerance = RELATIVE_TOLERANCE * (np.abs(left) + np.abs(right)) / weight
            if np.any(np.abs(value.astype(np.float64) - (left + right) / weight) > tolerance):
                raise ValueError("Unmasked reducer differs from the reference weighted mean.")
        return self._publish(self._candidate(aggregate), None)

    def _reference_mean(self, name):
        # The trusted fixture can inspect original processed deltas. A production
        # masking protocol would not expose these to the receiving server.
        first, second = self.session.roster
        return (self._reference_numerator(first, name) + self._reference_numerator(second, name)) / sum(
            self.session.weights.values()
        )

    def _candidate(self, aggregate):
        candidate = {}
        limit = np.finfo(np.float32).max
        for name, value in aggregate.items():
            if not np.isfinite(value).all() or np.any(np.abs(value) > limit):
                raise ValueError("The aggregate cannot be represented as finite FP32.")
            _compare(value.astype(np.float32).astype(np.float64), value.astype(np.float64))
            current = self._global[name]
            updated = current.astype(np.float64) + value
            if not np.isfinite(updated).all() or np.any(np.abs(updated) > limit):
                raise ValueError("The candidate cannot be represented as finite FP32.")
            cast = updated.astype(np.float32)
            if np.any((value != 0) & (cast == current)):
                raise ValueError("The candidate FP32 cast would erase an update.")
            # Publication rounds the new parameter once. Validate against the
            # new parameter's magnitude, not the much smaller update's ULP.
            rounding_bound = (np.finfo(np.float32).eps * np.abs(updated) + 2.0**-149) / 2
            if np.any(np.abs(cast.astype(np.float64) - updated) > rounding_bound):
                raise ValueError("The candidate exceeded one FP32 rounding.")
            candidate[name] = cast
        _validate_named(self.schema, candidate, np.dtype("float32"))
        return candidate

    def complete_masked(self, submissions):
        """Validate a full Flower roster and reduce already-weighted numerators once."""
        self._require_active()
        self._sealed = True
        if not self._masks:
            raise ValueError("Masking is disabled.")
        submissions = list(submissions)
        self._require_roster([client for client, _ in submissions])
        self._require_roster(list(self._processed))
        decoded = []
        wire_bytes = 0
        for client, payload in submissions:
            if (
                payload.tensor_type != MASKED_TENSOR_TYPE or len(payload.tensors) != 2
                or payload.tensors[0] != self._binding(client)
            ):
                raise ValueError("Masked payload binding or transport does not match this round.")
            numerator = self.session.upstream.communication.decode_payload(payload.tensors[1], MAX_CODEC_BYTES)
            self._check_numerator(client, numerator)
            decoded.append((client, numerator))
            wire_bytes += sum(map(len, payload.tensors))
        # Each validated numerator is bounded by 2**100, so summing the two
        # FP64 numerators and dividing by a positive weight cannot overflow.
        with np.errstate(over="raise", invalid="raise"):
            aggregate = self.session.upstream.aggregation.aggregate_masked_weighted_updates(
                decoded, self.session.weights, self.session.roster,
            )
        _validate_named(self.schema, aggregate, np.dtype("float64"))
        for name, value in aggregate.items():
            _compare(value, self._reference_mean(name))
        return self._publish(self._candidate(aggregate), wire_bytes), wire_bytes
