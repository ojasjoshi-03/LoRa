"""Trusted, non-exporting SFT noise-processing experiment."""

import math
import secrets
from numbers import Real

import numpy as np

from federated.controlled_privacy import _validate_named
from federated.member3_source import DEFAULT_REPO, load_member3_source


EXTRA_RAM_BYTES = 128 * 2**20


def validate_opt_in(config, options):
    if config["training_method"] != "sft" or config["transport"] != "fp32":
        raise ValueError("The trusted noise experiment supports only the bounded SFT FP32 profile.")
    if not isinstance(options, dict) or set(options) != {"trusted_no_export", "clipping_bound", "noise_multiplier"}:
        raise ValueError("Supply only trusted_no_export, clipping_bound and noise_multiplier.")
    if options["trusted_no_export"] is not True:
        raise ValueError("The noise experiment requires a trusted, non-exporting run.")
    bound, multiplier = options["clipping_bound"], options["noise_multiplier"]
    for value in (bound, multiplier):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
            raise ValueError("Noise requires a finite positive bound and multiplier.")
    if not (1e-12 <= bound <= 1e12 and 1e-12 <= bound * multiplier <= 1e12):
        raise ValueError("Clipping bound or coordinate noise scale is outside the experimental range.")
    return float(bound), float(multiplier)


class GaussianPostDelta:
    """Apply one clipped/noisy unweighted delta per configured client and round."""

    def __init__(self, config, options, member3_repo=DEFAULT_REPO):
        self.bound, self.multiplier = validate_opt_in(config, options)
        self.roster = tuple(config["expected_roster"])
        self.round_count = config["rounds"]
        self._dp = load_member3_source(member3_repo).dp
        self._entropy = secrets.randbits(128)
        self._seen = set()
        self._processed = set()
        self._manifest = None

    def __call__(self, schema, arrays, client, round_num):
        key = (round_num, client)
        if (
            client not in self.roster or type(round_num) is not int or not 1 <= round_num <= self.round_count
            or key in self._seen
        ):
            raise ValueError("Unexpected or repeated experimental client update.")
        schema.validate_arrays(arrays)
        delta = dict(zip(schema.names, arrays))
        _validate_named(schema, delta, np.dtype("float32"))
        manifest = schema.to_manifest()
        if self._manifest is not None and manifest != self._manifest:
            raise ValueError("Experimental adapter schema changed during execution.")
        self._manifest = manifest
        self._seen.add(key)
        rng = np.random.default_rng(np.random.SeedSequence(self._entropy, spawn_key=(round_num, self.roster.index(client))))
        wide = {name: value.astype(np.float64) for name, value in delta.items()}
        with np.errstate(over="raise", invalid="raise"):
            noisy = self._dp.apply_differential_privacy(wide, self.bound, self.multiplier, generator=rng)
            result = {name: value.astype(np.float32) for name, value in noisy.items()}
        _validate_named(schema, result, np.dtype("float32"))
        self._processed.add(key)
        return list(result.values())

    def verify_completed(self, schema):
        expected = {(number, client) for number in range(1, self.round_count + 1) for client in self.roster}
        if schema is None or self._manifest != schema.to_manifest() or self._processed != expected:
            raise ValueError("Experimental processing evidence is incomplete.")
