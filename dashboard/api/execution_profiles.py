"""Profile validation and CPU-only host/asset inspection."""

import hashlib
import os
import shutil
import sys
from importlib.metadata import distributions
from pathlib import Path

import psutil
from pydantic import BaseModel, ConfigDict, Field, StrictInt

ROOT = Path(__file__).resolve().parents[2]
ML = ROOT / "member2_llm"
MEMBER1 = ROOT / "federated-learning-engine"
VENV = ML / "venv"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
STORAGE = "outputs/dashboard_execution"
sys.path.insert(0, str(ML))
from experiments.m7_backends import RUNTIME_PINS
from experiments.m7_config import DPO_DATA_SHA256, GIB, load_member1_management, profile, validate_config
from experiments.replay_m6c2 import load_member1_telemetry

TRANSPORTS = ("fp32", "adaptive_bundle")
PROFILES = {f"{mode}-{transport}": (mode,transport)
            for mode in ("synthetic","sft","dpo") for transport in TRANSPORTS}
SIM_LIMITS = {"min_free_ram_bytes": 5*GIB//4, "min_free_disk_bytes": GIB, "max_memory_load_pct": 88}


class ExecutionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    profile_id: str = Field(max_length=40)
    configuration: dict[str, StrictInt] = Field(default_factory=dict, max_length=2)


def resolve(request, run_id, directory):
    if request.profile_id not in PROFILES:
        raise ValueError("Unsupported execution profile.")
    method, transport = PROFILES[request.profile_id]
    options = request.configuration
    if method != "synthetic":
        if options:
            raise ValueError("The verified actual-model profile has immutable settings.")
        config = profile(method, run_id=run_id, output_dir=directory, transport=transport)
        validator, _ = load_member1_management(MEMBER1)
        return validate_config(config, validator)
    rounds, seed = options.get("rounds", 1), options.get("seed", 42)
    if set(options)-{"rounds","seed"} or not 1 <= rounds <= 4 or not 0 <= seed <= 2**32-1:
        raise ValueError("Simulation supports 1–4 rounds and a 32-bit unsigned seed.")
    roster = ["client_0","client_1"]
    return {
        "run_id":run_id,"output_dir":str(directory),"training_method":"simulation","model":"synthetic_lora",
        "model_revision":"synthetic","dataset":"synthetic_updates","dataset_revision":"synthetic",
        "partition":"logical_clients","schema_version":1,"num_clients":len(roster),"rounds":rounds,
        "expected_roster":roster,"assigned_examples":dict.fromkeys(roster,0),"aggregation_weights":dict.fromkeys(roster,1),
        "optimizer_steps_per_client_round":0,"examples_per_local_step":0,"learning_rate":None,"seed":seed,
        "beta":None,"max_sequence_length":None,"transport":transport,"device":"cpu","dp_enabled":False,
        "masking_enabled":False,"resources":dict(SIM_LIMITS),
    }


def snapshot(kind, repo, revision):
    home = Path(os.environ.get("HF_HOME", Path.home()/".cache"/"huggingface"))
    cache = Path(os.environ.get("HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", home/"hub")))
    return cache / (kind+"--"+repo.replace("/","--")) / "snapshots" / revision


def digest(path):
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream,"sha256").hexdigest()
    except OSError:
        return None


def find_assets(config):
    if config["training_method"]=="simulation":
        return []
    model = snapshot("models", config["model"], config["model_revision"])
    return [
        {"name":"Pinned model snapshot", "available":(model/"config.json").is_file()
         and (model/"tokenizer_config.json").is_file()
         and any((model/name).is_file() for name in ("model.safetensors","pytorch_model.bin"))},
        *([
            {"name":"Pinned Alpaca cache", "available":any(snapshot("datasets",config["dataset"],config["dataset_revision"]).glob("data/*.parquet"))},
            {"name":"Verified M2 SFT adapter", "available":digest(ML/"outputs/adapters/m2_sft_adapter/adapter_model.safetensors")==config["initial_adapter"]["sha256"]
             and (ML/"outputs/adapters/m2_sft_adapter/adapter_config.json").is_file()},
        ] if config["training_method"]=="sft" else [
            {"name":"Pinned preference subset", "available":digest(ML/"data/preferences/m6b2_hh_rlhf_subset.json")==DPO_DATA_SHA256},
        ]),
    ]


def inspect(config, root):
    memory=psutil.virtual_memory()
    disk=shutil.disk_usage(root)
    resources={"memory_available_bytes":memory.available,"memory_total_bytes":memory.total,
               "memory_load_percent":memory.percent,"disk_free_bytes":disk.free,"logical_cpus":psutil.cpu_count(),
               "device":"cpu","gpu_available":None,"gpu_memory_available_bytes":None}
    limits=config["resources"]
    blockers=[]
    if memory.available<limits["min_free_ram_bytes"] or memory.percent>=limits["max_memory_load_pct"]:
        blockers.append("Host RAM is outside the runner resource gate.")
    if disk.free<limits["min_free_disk_bytes"]:
        blockers.append("Free disk is below the runner resource gate.")
    if not PYTHON.is_file():
        blockers.append("The existing project Python runtime is unavailable.")
    else:
        sites=[VENV/"Lib/site-packages",*(VENV/"lib").glob("python*/site-packages")]
        installed={item.metadata["Name"].lower().replace("_","-"):item.version.split("+",1)[0]
                   for item in distributions(path=[str(p) for p in sites]) if item.metadata["Name"]}
        pins=RUNTIME_PINS if config["training_method"]!="simulation" else {
            name:RUNTIME_PINS[name] for name in ("torch","flwr","transformers","peft","safetensors")}
        for name, expected in pins.items():
            if installed.get(name)!=expected:
                blockers.append(f"The existing runtime requires {name}=={expected}.")
    assets=find_assets(config)
    blockers.extend(item["name"]+" is missing or does not match its pinned identity." for item in assets if not item["available"])
    if config["training_method"]!="simulation":
        if root!=ML:
            blockers.append("Actual-model execution requires the original project output root.")
        if (ML/"outputs/.m7-2a-active").exists():
            blockers.append("The unified actual-model runner is locked.")
    try:
        load_member1_telemetry(MEMBER1)
        load_member1_management(MEMBER1)
    except (ValueError,OSError):
        blockers.append("Pinned Member 1 runner or telemetry source is unavailable.")
    return resources,assets,blockers
