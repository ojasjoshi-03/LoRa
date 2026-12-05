from typing import Any, Protocol

import numpy as np
import torch

from federated.adapter_schema import AdapterSchema
from federated.parameter_utils import lora_dict_to_ndarrays, ndarrays_to_lora_dict


class PrivacyProcessor(Protocol):
    """The interface implemented by Member 3's PrivacyEngine."""

    def process_update(
        self,
        delta: dict[str, torch.Tensor],
        num_examples: int | None = None,
        config: dict[str, Any] | None = None,
        mask: dict[str, np.ndarray] | None = None,
    ) -> list[np.ndarray]: ...


class PassThroughPrivacyProcessor:
    """Return the named update in lexical order with its FP32 values intact."""

    def process_update(
        self,
        delta: dict[str, torch.Tensor],
        num_examples: int | None = None,
        config: dict[str, Any] | None = None,
        mask: dict[str, np.ndarray] | None = None,
    ) -> list[np.ndarray]:
        if (config and config.get("enable_dp")) or mask is not None:
            raise ValueError("M5-B1 supports privacy pass-through only.")
        arrays, _ = lora_dict_to_ndarrays(delta)
        return arrays


def process_delta_passthrough(
    schema: AdapterSchema,
    processor: PrivacyProcessor,
    arrays: list[np.ndarray],
    num_examples: int,
) -> list[np.ndarray]:
    schema.validate_arrays(arrays)
    named_delta = ndarrays_to_lora_dict(arrays, schema.names)
    processed = processor.process_update(
        named_delta, num_examples=num_examples, config={"enable_dp": False}, mask=None,
    )
    schema.validate_arrays(processed)
    for name, before, after in zip(schema.names, arrays, processed):
        if not np.array_equal(before.view(np.uint32), after.view(np.uint32)):
            raise ValueError(f"Privacy pass-through changed adapter tensor {name!r} or its position.")
    return list(processed)
