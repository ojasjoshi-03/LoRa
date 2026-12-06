"""Planning bounds for an ideal fixed-roster Gaussian release."""

import math
from dataclasses import dataclass
from numbers import Real


@dataclass(frozen=True)
class IdealGaussianBound:
    sensitivity: float
    standard_deviation: float
    composed_rho: float
    conditional_epsilon: float


def ideal_gaussian_bound(*, clipping_bound, noise_multiplier, weights, releases, delta, observation):
    """Compose ideal Gaussian releases under replace-one-client adjacency.

    One changed client per release affects at most one coordinate block of the
    joint individual-update observation. No participation amplification applies.
    """
    for value in (clipping_bound, noise_multiplier, delta):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
            raise ValueError("Expected finite positive Gaussian parameters.")
    if delta >= 1 or type(releases) is not int or releases < 1:
        raise ValueError("Expected delta in (0,1) and a positive integer release count.")
    weights = tuple(weights)
    if len(weights) < 2 or any(type(weight) is not int or weight <= 0 for weight in weights):
        raise ValueError("Expected a fixed full roster with positive public integer weights.")
    total = sum(weights)
    normalized = [weight / total for weight in weights]
    factor = 1.0
    sigma_factor = 1.0
    if observation == "trusted_aggregate":
        factor = max(normalized)
        sigma_factor = math.hypot(*normalized)
    elif observation != "individual_noisy_updates":
        raise ValueError("No bound is available for this observer, including raw updates.")

    sensitivity = 2 * clipping_bound * factor
    sigma = clipping_bound * noise_multiplier * sigma_factor
    try:
        ratio = 2 * factor / (noise_multiplier * sigma_factor)
        rho = releases * (ratio ** 2 / 2)
        epsilon = rho + 2 * math.sqrt(rho) * math.sqrt(-math.log(delta))
    except (OverflowError, ZeroDivisionError) as error:
        raise ValueError("Gaussian accounting parameters exceed the numeric range.") from error
    if not all(math.isfinite(value) and value > 0 for value in (sensitivity, sigma, rho, epsilon)):
        raise ValueError("Gaussian accounting parameters exceed the numeric range.")
    return IdealGaussianBound(sensitivity, sigma, rho, epsilon)
