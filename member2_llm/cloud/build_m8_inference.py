"""Build the exact inference supplement without base-model weights."""

import hashlib
import json
from pathlib import Path

from cloud.build_colab_package import ROOT, build
from cloud.m7_archive import MANIFEST, checked_members
from cloud.m8_demo_contract import CHECKPOINTS, MODEL, REVISION


OUTPUT = ROOT/"outputs/cloud/M8_Comparative_Inference_Supplement.zip"


def main():
    files={
        name:(ROOT/"cloud"/name).read_bytes()
        for name in ("m8_comparative_inference.py","m8_demo_contract.py")
    }
    for id,(_,folder,expected) in CHECKPOINTS.items():
        adapter=ROOT/"outputs/adapters"/folder
        weights=(adapter/"adapter_model.safetensors").read_bytes()
        if hashlib.sha256(weights).hexdigest()!=expected:
            raise RuntimeError(f"Adapter mismatch: {id}.")
        if id!="m2-sft":
            for name in ("adapter_config.json","adapter_model.safetensors"):
                files[f"outputs/adapters/{folder}/{name}"]=(adapter/name).read_bytes()
    files[MANIFEST]=json.dumps({
        "schema_version":1,"model":MODEL,"model_revision":REVISION,"training":False,
        "files":{name:hashlib.sha256(raw).hexdigest() for name,raw in sorted(files.items())},
    },indent=2).encode()
    build(OUTPUT,inputs=(),package_inits=files)
    raw=OUTPUT.read_bytes()
    checked_members(raw)
    print(OUTPUT,len(raw),hashlib.sha256(raw).hexdigest())


if __name__=="__main__":
    main()
