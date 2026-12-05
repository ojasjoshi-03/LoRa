from dataclasses import dataclass
from math import prod
from typing import Mapping, Sequence

import numpy as np
import torch


@dataclass(frozen=True)
class AdapterTensor:
    name: str
    shape: tuple[int, ...]
    dtype: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Adapter tensor name must be a non-empty string.")
        if not isinstance(self.shape, tuple) or not self.shape or any(
            type(size) is not int or size <= 0 for size in self.shape
        ):
            raise ValueError(f"Invalid adapter tensor shape for {self.name!r}: {self.shape!r}.")
        if not isinstance(self.dtype, str) or self.dtype != "float32":
            raise ValueError(f"Invalid adapter tensor dtype for {self.name!r}: expected float32.")


@dataclass(frozen=True)
class AdapterSchema:
    """Version 1 is a lexically ordered manifest of named FP32 adapter tensors."""

    version: int
    tensors: tuple[AdapterTensor, ...]

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version != 1:
            raise ValueError(f"Unsupported adapter schema version: {self.version!r}.")
        if not isinstance(self.tensors, tuple) or not self.tensors or any(
            not isinstance(entry, AdapterTensor) for entry in self.tensors
        ):
            raise ValueError("Adapter schema must contain a non-empty sequence of tensor entries.")
        if self.names != tuple(sorted(set(self.names))):
            raise ValueError("Adapter schema tensor names must be unique and in lexical order.")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(entry.name for entry in self.tensors)

    @property
    def parameter_count(self) -> int:
        return sum(prod(entry.shape) for entry in self.tensors)

    @classmethod
    def from_state_dict(cls, state: Mapping[str, torch.Tensor]) -> "AdapterSchema":
        if not isinstance(state, Mapping) or any(not isinstance(name, str) for name in state):
            raise ValueError("Adapter state must map tensor names to PyTorch tensors.")
        entries = []
        for name in sorted(state):
            tensor = state[name]
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"Adapter tensor {name!r} must be a PyTorch tensor.")
            entries.append(AdapterTensor(name, tuple(tensor.shape), str(tensor.dtype).removeprefix("torch.")))
        return cls(version=1, tensors=tuple(entries))

    def to_manifest(self) -> dict:
        return {
            "version": self.version,
            "tensors": [
                {"name": entry.name, "shape": list(entry.shape), "dtype": entry.dtype}
                for entry in self.tensors
            ],
        }

    @classmethod
    def from_manifest(cls, manifest: dict) -> "AdapterSchema":
        if not isinstance(manifest, dict) or set(manifest) != {"version", "tensors"}:
            raise ValueError("Malformed adapter schema manifest.")
        if not isinstance(manifest["tensors"], list):
            raise ValueError("Adapter schema tensor entries must be a list.")
        entries = []
        for entry in manifest["tensors"]:
            if (
                not isinstance(entry, dict)
                or set(entry) != {"name", "shape", "dtype"}
                or not isinstance(entry["shape"], list)
                or not isinstance(entry["dtype"], str)
            ):
                raise ValueError("Malformed adapter schema tensor entry.")
            entries.append(AdapterTensor(entry["name"], tuple(entry["shape"]), entry["dtype"]))
        return cls(version=manifest["version"], tensors=tuple(entries))

    def validate_tensors(self, state: Mapping[str, torch.Tensor]) -> None:
        if not isinstance(state, Mapping) or any(not isinstance(name, str) for name in state):
            raise ValueError("Adapter update must map tensor names to PyTorch tensors.")
        expected = set(self.names)
        missing, unexpected = expected - state.keys(), state.keys() - expected
        if missing or unexpected:
            raise ValueError(
                f"Adapter tensor keys differ: missing={sorted(missing)}, unexpected={sorted(unexpected)}."
            )
        for entry in self.tensors:
            tensor = state[entry.name]
            if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32:
                raise ValueError(f"Invalid dtype for adapter tensor {entry.name!r}: expected PyTorch float32.")
            self._validate_shape(entry, tuple(tensor.shape))

    def validate_arrays(self, arrays: Sequence[np.ndarray]) -> None:
        if not isinstance(arrays, (list, tuple)) or len(arrays) != len(self.tensors):
            raise ValueError(f"Expected {len(self.tensors)} ordered adapter arrays.")
        for entry, array in zip(self.tensors, arrays):
            if not isinstance(array, np.ndarray) or array.dtype != np.float32:
                raise ValueError(f"Invalid dtype for adapter array {entry.name!r}: expected NumPy float32.")
            self._validate_shape(entry, array.shape)

    @staticmethod
    def _validate_shape(entry: AdapterTensor, shape: tuple[int, ...]) -> None:
        if shape != entry.shape:
            raise ValueError(f"Shape mismatch for tensor {entry.name!r}: expected {entry.shape}, got {shape}.")
