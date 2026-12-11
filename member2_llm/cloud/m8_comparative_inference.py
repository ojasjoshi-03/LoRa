"""Run matched FP32 TinyLlama inference in a prepared Colab GPU runtime."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from m8_demo_contract import CHECKPOINTS, DECODING, MODEL, PROMPTS, REVISION, SOURCE


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True, help="Verified extracted M7 v3 package")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-model", action="store_true", help="Explicitly acquire the pinned cached snapshot in Colab")
    args = parser.parse_args()
    if not sys.platform.startswith("linux") or not Path("/content").is_dir():
        parser.error("Use a Colab Linux GPU runtime.")
    workspace = args.workspace.resolve(strict=True)
    if args.output.exists():
        parser.error("Choose a new output path to preserve previous evidence.")
    sys.path.insert(0, str(workspace))
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from cloud import colab_runner

    if colab_runner.REVISION != REVISION:
        raise RuntimeError("The extracted M7 package has a different model revision.")
    colab_runner.check_optional_torchao()
    host = colab_runner.linux_resources(workspace)
    gib = 2**30
    weight_bytes = colab_runner.BASE_PARAMETERS * 4
    if host["available_ram_bytes"] < weight_bytes + 2*gib or host["memory_load_pct"] >= 85:
        raise RuntimeError("Insufficient host RAM for the bounded FP32 inference comparison.")
    if args.prepare_model and host["free_disk_bytes"] < 5*gib:
        raise RuntimeError("At least 5 GiB of disk is required before explicit model acquisition.")
    if not args.prepare_model:
        os.environ.update(HF_HUB_OFFLINE="1")

    verified = {}
    for id,(label,folder,sha) in CHECKPOINTS.items():
        root = workspace if id == "m2-sft" else Path(__file__).resolve().parent
        adapter = root/"outputs"/"adapters"/folder
        if digest(adapter/"adapter_model.safetensors") != sha:
            raise ValueError(f"SHA-256 mismatch for {id}.")
        config = json.loads((adapter/"adapter_config.json").read_text())
        if config.get("base_model_name_or_path") != MODEL or config.get("revision") not in (None, REVISION):
            raise ValueError(f"Invalid base identity for {id}.")
        verified[id]=(label,adapter,sha)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or torch.cuda.mem_get_info(0)[0] < weight_bytes + 5*gib//4:
        raise RuntimeError("Insufficient free CUDA VRAM for bounded FP32 inference.")
    if args.prepare_model:
        colab_runner.download_pinned_model(args.model_dir)
    model_dir=args.model_dir.resolve(strict=True)
    if any(not (model_dir/name).is_file() for name in colab_runner.MODEL_FILES):
        raise ValueError("Pinned model snapshot files are incomplete.")
    snapshot_hashes={
        "model.safetensors":"6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933",
        "config.json":"486bedda3a6988332e60d9638a09ca4b260d34ebcf1b19e22cf3b140b63d8fe9",
        "generation_config.json":"18046d04f5bd8b4998095ecabdd17a1bf0053d9acdccead4a05be4a3575f3c5c",
        "special_tokens_map.json":"82d96d7a9e6ced037f12394b7ea6a5b02e6ca87e0d11edaa8d60d9be857ce7db",
        "tokenizer.json":"bcd04f0eadf90287bd26e1a183ac487d8a141b09b06aecb7725bbdd343640f2e",
        "tokenizer.model":"9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347",
        "tokenizer_config.json":"7b41ba7d0eb91e77914ca3dafde559ea3e19878769b7e68409e89bed5222e77a",
    }
    for name, expected in snapshot_hashes.items():
        if digest(model_dir/name)!=expected:
            raise ValueError(f"Pinned checkpoint checksum mismatch: {name}.")
    colab_runner.configure_torch("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    if not isinstance(tokenizer.chat_template,str) or tokenizer.eos_token_id is None:
        raise ValueError("The verified tokenizer must provide a chat template and EOS token.")
    prompts=[]
    encoded={}
    for id,text in PROMPTS.items():
        formatted=tokenizer.apply_chat_template([{"role":"user","content":text}],tokenize=False,add_generation_prompt=True)
        inputs=tokenizer(formatted,return_tensors="pt",add_special_tokens=False)
        ids=inputs["input_ids"][0].tolist()
        if not 0<len(ids)<=128:
            raise ValueError("Predefined prompt exceeds the verified token budget.")
        prompts.append({"id":id,"text":text,"input_token_count":len(ids),
                        "input_sha256":hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()})
        encoded[id]=inputs
    host = colab_runner.linux_resources(workspace)
    if host["available_ram_bytes"] < weight_bytes + 2*gib or host["memory_load_pct"] >= 85:
        raise RuntimeError("Host memory fell below the inference gate before model loading.")
    if torch.cuda.mem_get_info(0)[0] < weight_bytes + 5*gib//4:
        raise RuntimeError("CUDA memory fell below the inference gate before model loading.")
    base=AutoModelForCausalLM.from_pretrained(model_dir,torch_dtype=torch.float32,
                                          device_map={"":"cuda:0"},attn_implementation="eager",
                                          local_files_only=True)
    model=PeftModel.from_pretrained(base,verified["m2-sft"][1],adapter_name="m2-sft",is_trainable=False)
    for name,(_,adapter,_) in verified.items():
        if name!="m2-sft":
            model.load_adapter(adapter,adapter_name=name,is_trainable=False)
    model.eval()
    outputs=[]
    with torch.inference_mode():
        for name in verified:
            model.set_adapter(name)
            for id,inputs in encoded.items():
                batch={key:value.to("cuda:0") for key,value in inputs.items()}
                torch.cuda.synchronize()
                started=time.perf_counter()
                output=model.generate(**batch,**DECODING,pad_token_id=tokenizer.eos_token_id)
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-started
                tokens=output[0,batch["input_ids"].shape[1]:]
                if not 0<tokens.numel()<=DECODING["max_new_tokens"]:
                    raise ValueError("Generation returned an invalid token count.")
                outputs.append({"checkpoint_id":name,"prompt_id":id,"response":tokenizer.decode(tokens,skip_special_tokens=True),
                                "generated_token_count":tokens.numel(),"duration_seconds":elapsed})
    record={"schema_version":1,"source":SOURCE,"model":MODEL,"revision":REVISION,"tokenizer_revision":REVISION,
            "device":torch.cuda.get_device_name(0),"dtype":"float32","generation":DECODING,
            "prompt_format":"tinyllama_chat_template","template_sha256":hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
            "prompts":prompts,"checkpoints":[{"id":id,"label":label,"sha256":sha} for id,(label,_,sha) in verified.items()],
            "responses":outputs}
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(record,stream,indent=2,ensure_ascii=False,allow_nan=False)
        stream.write("\n")
    print(f"Exported {len(outputs)} genuine checkpoint/prompt responses to {args.output.name}.")


if __name__=="__main__":
    main()
