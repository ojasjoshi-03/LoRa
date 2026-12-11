"""Bounded, synthetic-only entry points to the existing research mechanisms."""

import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal

import psutil
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator


ROOT = Path(__file__).resolve().parents[2]
ML = ROOT / "member2_llm"
PYTHON = ML / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
router = APIRouter(prefix="/api/mechanisms")
compression_lock = Lock()
Scalar = Annotated[FiniteFloat, Field(ge=-10000, le=10000)]
Vector = Annotated[list[Scalar], Field(min_length=1, max_length=64)]
Weight = Annotated[int, Field(ge=1, le=10000)]
Seed = Annotated[int, Field(ge=0, le=2**32-1)]
Positive = Annotated[FiniteFloat, Field(gt=0, le=10000)]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Clip(Input):
    vector: Vector
    bound: Positive


class Noise(Input):
    vector: Vector
    bound: Positive
    multiplier: Positive
    seed: Seed | None = None


class Mask(Input):
    clients: Annotated[list[Vector], Field(min_length=2,max_length=8)]
    weights: Annotated[list[Weight], Field(min_length=2,max_length=8)]
    seed: Seed | None = None
    enabled: bool

    @model_validator(mode="after")
    def match_clients(self):
        if len(self.clients) != len(self.weights) or any(len(v) != len(self.clients[0]) for v in self.clients):
            raise ValueError("Supply one weight per equally sized client vector")
        return self


class Accounting(Input):
    clipping_bound: Positive
    noise_multiplier: Positive
    weights: Annotated[list[Weight], Field(min_length=2,max_length=8)]
    releases: Annotated[int,Field(ge=1,le=100000)]
    delta: Annotated[FiniteFloat,Field(gt=0,lt=1)]
    observation: Literal["trusted_aggregate","individual_noisy_updates"]


class CompressionInput(Input):
    tensors: Annotated[list[Vector],Field(min_length=2,max_length=6)]
    sparsity: Annotated[FiniteFloat,Field(ge=0,lt=1)]


class Result(BaseModel):
    source: Literal["synthetic_simulation","mathematical_illustration"]
    implementation: str


class ClipResult(Result):
    original: list[float]
    transformed: list[float]
    original_norm: float
    clipped_norm: float
    scaling: float


class NoiseResult(Result):
    original: list[float]
    transformed: list[float]
    noise: list[float]
    expected_std: float
    sample_mean: float
    sample_std: float


class MaskResult(Result):
    contributions: list[list[float]]
    before: list[float]
    after: list[float]
    cancellation_error: float


class AccountingResult(Result):
    sensitivity: float
    standard_deviation: float
    composed_rho: float
    conditional_epsilon: float


class TensorResult(BaseModel):
    name: str
    tier: str
    norm: float
    scale: float
    sparsity: float
    max_error: float
    original: list[float]
    pruned: list[float]
    quantized: list[int]
    reconstructed: list[float]


class CompressionResult(Result):
    tensors: list[TensorResult]
    fp32_bytes: int
    adaptive_bytes: int
    threshold: float


@lru_cache(maxsize=2)
def open_module(name):
    spec = importlib.util.spec_from_file_location("fedalign_" + name, ML / "federated" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def privacy():
    try:
        return open_module("member3_source").load_member3_source()
    except (ImportError, OSError, ValueError) as error:
        raise HTTPException(503, "Pinned privacy mechanism source or NumPy is unavailable") from error


class MechanismCapabilities(BaseModel):
    compression: bool
    clipping: bool
    noise: bool
    masking: bool
    accounting: bool


@router.get("/capabilities", response_model=MechanismCapabilities)
def mechanism_capabilities():
    numpy_ready = importlib.util.find_spec("numpy") is not None
    privacy_ready = numpy_ready and (ROOT/"privacy-preservation-model"/".git").exists()
    return MechanismCapabilities(compression=PYTHON.is_file(), clipping=privacy_ready, noise=privacy_ready,
                                 masking=privacy_ready, accounting=True)


@router.post("/clipping", response_model=ClipResult)
def clipping(request: Clip):
    engine = privacy()
    import numpy as np
    vector = np.array(request.vector, dtype=np.float64)
    output = engine.dp.clip_update({"vector":vector}, request.bound)["vector"]
    norm = float(np.linalg.norm(vector))
    clipped = float(np.linalg.norm(output))
    return ClipResult(source="synthetic_simulation", implementation="Member 3 pinned clipping", original=request.vector,
                      transformed=output.tolist(), original_norm=norm, clipped_norm=clipped, scaling=clipped/norm if norm else 1)


@router.post("/noise", response_model=NoiseResult)
def noise(request: Noise):
    engine = privacy()
    import numpy as np
    vector = np.array(request.vector, dtype=np.float64)
    output = engine.dp.add_gaussian_noise({"vector":vector}, request.multiplier, request.bound, seed=request.seed)["vector"]
    sample = output - vector
    return NoiseResult(source="synthetic_simulation", implementation="Member 3 pinned Gaussian noise",
                       original=request.vector, transformed=output.tolist(), noise=sample.tolist(),
                       expected_std=request.bound*request.multiplier, sample_mean=float(sample.mean()),
                       sample_std=float(sample.std()))


@router.post("/masking", response_model=MaskResult)
def masking(request: Mask):
    engine = privacy()
    import numpy as np
    roster = [f"client_{index}" for index in range(len(request.clients))]
    weights = dict(zip(roster, request.weights))
    vectors = np.array(request.clients, dtype=np.float64)
    updates = [{"vector":vector} for vector in vectors]
    masks = engine.aggregation.generate_canceling_masks(updates[0], len(roster), seed=request.seed) if request.enabled else [
        {"vector":np.zeros_like(vectors[0])} for _ in roster]
    contributions = [engine.aggregation.mask_weighted_update(update, weight, mask)
                     for update, weight, mask in zip(updates, request.weights, masks)]
    before = np.average(vectors, weights=request.weights,axis=0)
    after = engine.aggregation.aggregate_masked_weighted_updates(dict(zip(roster,contributions)),weights,roster)["vector"]
    return MaskResult(source="synthetic_simulation", implementation="Member 3 pinned weighted masking",
                      contributions=[row["vector"].tolist() for row in contributions], before=before.tolist(),
                      after=after.tolist(), cancellation_error=float(np.max(np.abs(after-before))))


@router.post("/accounting", response_model=AccountingResult)
def accounting(request: Accounting):
    try:
        result = open_module("gaussian_accounting").ideal_gaussian_bound(**request.model_dump())
    except ValueError as error:
        raise HTTPException(422, "Inputs exceed the ideal accountant's numerical range") from error
    return AccountingResult(source="mathematical_illustration", implementation="Verified ideal Gaussian accountant", **asdict(result))


@router.post("/compression", response_model=CompressionResult)
def compression(request: CompressionInput):
    if not PYTHON.is_file():
        raise HTTPException(503, "Existing project runtime is unavailable")
    if psutil.virtual_memory().available < 1024**3 or not compression_lock.acquire(blocking=False):
        raise HTTPException(503, "Compression worker is busy or host memory is below 1 GiB")
    try:
        completed = subprocess.run(
            [str(PYTHON), "-B", str(Path(__file__).with_name("compression_worker.py"))],
            input=request.model_dump_json(), text=True, capture_output=True, timeout=40, check=True,
            cwd=ML, env={**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1"},
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        return CompressionResult.model_validate(json.loads(completed.stdout))
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        raise HTTPException(503, "The existing CPU compression worker could not complete this input") from error
    finally:
        compression_lock.release()
