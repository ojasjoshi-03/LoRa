import pytest

from model.model_manager import ModelManager
from model.lora_config import create_lora_config
from model.parameter_utils import get_parameter_statistics, verify_freezing_and_lora

@pytest.fixture
def manager():
    return ModelManager("sshleifer/tiny-gpt2", dtype="float32")

def test_load_tokenizer(manager):
    tokenizer = manager.load_tokenizer()
    assert tokenizer is not None
    assert tokenizer.pad_token is not None

def test_load_base_model(manager):
    model = manager.load_base_model()
    assert model is not None
    assert model.config.model_type == "gpt2"

def test_lora_attachment_and_parameters(manager):
    base_model = manager.load_base_model()
    lora_config = create_lora_config(r=8, alpha=16, dropout=0.0, target_modules=["c_attn"])
    peft_model = manager.apply_lora(base_model, lora_config)
    
    assert peft_model is not None
    
    stats = get_parameter_statistics(peft_model)
    assert stats["total_parameters"] > 0
    assert stats["trainable_parameters"] > 0
    assert stats["trainable_percentage"] > 0
    
    verification = verify_freezing_and_lora(peft_model)
    assert verification["base_model_trainable"] == 0
    assert verification["base_model_frozen_pass"] is True
    assert verification["lora_trainable"] > 0
    assert verification["lora_trainable_pass"] is True
    assert verification["lora_modules_detected"] > 0
