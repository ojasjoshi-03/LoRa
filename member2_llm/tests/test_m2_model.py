import pytest
import torch
import yaml
from model.model_manager import ModelManager
from model.lora_config import create_lora_config
from model.parameter_utils import get_parameter_statistics

def load_config():
    with open("configs/tinyllama.yaml", "r") as f:
        return yaml.safe_load(f)

@pytest.fixture(scope="module")
def config():
    return load_config()

def test_tinyllama_loading(config):
    model_name = config["model"]["name_or_path"]
    assert model_name == "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    
    manager = ModelManager(model_name)
    tokenizer = manager.load_tokenizer()
    model = manager.load_base_model()
    
    assert tokenizer is not None
    assert model is not None
    assert model.config.model_type == "llama"
    
def test_tinyllama_lora_attachment(config):
    manager = ModelManager(config["model"]["name_or_path"])
    model = manager.load_base_model()
    
    lora_params = config["lora"]
    lora_config = create_lora_config(
        r=lora_params["r"],
        alpha=lora_params["alpha"],
        dropout=lora_params["dropout"],
        target_modules=lora_params["target_modules"]
    )
    
    peft_model = manager.apply_lora(model, lora_config)
    
    assert peft_model is not None
    
    # Verify that base model parameters are frozen and LoRA parameters are trainable
    trainable_params = 0
    all_param = 0
    has_frozen_base = False
    has_trainable_lora = False
    
    for name, param in peft_model.named_parameters():
        num_params = param.numel()
        if num_params == 0 and hasattr(param, "ds_numel"):
            num_params = param.ds_numel
        
        all_param += num_params
        if param.requires_grad:
            trainable_params += num_params
            if "lora" in name.lower():
                has_trainable_lora = True
        else:
            if "lora" not in name.lower():
                has_frozen_base = True
                
    assert has_frozen_base, "Base model parameters should be frozen"
    assert has_trainable_lora, "LoRA parameters should be trainable"
    assert trainable_params > 0
    assert all_param > trainable_params
