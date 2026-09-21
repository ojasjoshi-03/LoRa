import os
import yaml

from model.model_manager import ModelManager
from model.lora_config import create_lora_config
from model.parameter_utils import get_parameter_statistics, verify_freezing_and_lora

def run_smoke_test():
    config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "model.yaml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    model_name = config["model"]["name_or_path"]
    dtype = config["model"]["dtype"]
    
    print(f"Loading Model: {model_name}...")
    manager = ModelManager(model_name, dtype=dtype)
    
    tokenizer = manager.load_tokenizer()
    print("Tokenizer loaded")
    
    base_model = manager.load_base_model()
    print("MODEL LOADED")
    
    prompt = "The privacy preserving framework"
    print(f"\nPrompt:\n{prompt}")
    
    response = manager.generate_text(base_model, tokenizer, prompt)
    print(f"\nResponse:\n{response}")
    
    print("\nApplying LoRA...")
    lora_config = create_lora_config(
        r=config["lora"]["r"],
        alpha=config["lora"]["alpha"],
        dropout=config["lora"]["dropout"],
        target_modules=config["lora"]["target_modules"]
    )
    
    peft_model = manager.apply_lora(base_model, lora_config)
    print("LoRA ATTACHED\n")
    
    stats = get_parameter_statistics(peft_model)
    print(f"Total parameters: {stats['total_parameters']}")
    print(f"Trainable parameters: {stats['trainable_parameters']}")
    print(f"Trainable percentage: {stats['trainable_percentage']:.4f}%\n")
    
    verification = verify_freezing_and_lora(peft_model)
    print(f"Base model trainable parameters: {verification['base_model_trainable']}")
    print(f"LoRA trainable parameters: {verification['lora_trainable']}")
    print(f"LoRA modules detected: {verification['lora_modules_detected']}")
    
    print(f"\nBase parameters frozen: {'PASS' if verification['base_model_frozen_pass'] else 'FAIL'}")
    print(f"LoRA parameters trainable: {'PASS' if verification['lora_trainable_pass'] else 'FAIL'}")

if __name__ == "__main__":
    run_smoke_test()
