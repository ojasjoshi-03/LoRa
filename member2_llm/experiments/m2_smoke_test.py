import yaml
import torch
from transformers import AutoTokenizer
from trl import SFTTrainer, SFTConfig
from data.dataset_manager import DatasetManager
from data.formatters import alpaca_formatter
from model.model_manager import ModelManager
from model.lora_config import create_lora_config
from model.parameter_utils import get_parameter_statistics

def main():
    print("=== M2-B Smoke Test ===")
    
    # 1. Load config
    with open("configs/tinyllama.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    model_name = config["model"]["name_or_path"]
    lora_params = config["lora"]
    
    print(f"\n1. Loading model: {model_name}")
    manager = ModelManager(model_name)
    tokenizer = manager.load_tokenizer()
    model = manager.load_base_model()
    
    print("\n2. Applying LoRA")
    print(f"Target modules: {lora_params['target_modules']}")
    lora_config = create_lora_config(
        r=lora_params["r"],
        alpha=lora_params["alpha"],
        dropout=lora_params["dropout"],
        target_modules=lora_params["target_modules"]
    )
    
    peft_model = manager.apply_lora(model, lora_config)
    
    # Record parameter stats
    stats = get_parameter_statistics(peft_model)
    print(f"Total params: {stats['total_parameters']} | Trainable: {stats['trainable_parameters']} | {stats['trainable_percentage']:.2f}%")
    
    print("\n3. Loading Dataset")
    dataset_manager = DatasetManager("tatsu-lab/alpaca", split="train[:100]")
    dataset = dataset_manager.load()
    print(f"Loaded {len(dataset)} examples.")
    
    print("\n4. Formatting Dataset")
    formatted_dataset = dataset_manager.format_dataset(alpaca_formatter)
    
    print("\nRepresentative formatted example:")
    print("-" * 50)
    print(formatted_dataset[0]["text"])
    print("-" * 50)
    
    print("\n5. SFT Readiness Check")
    training_args = SFTConfig(
        output_dir="./outputs",
        per_device_train_batch_size=1,
        max_steps=1,
        dataset_text_field="text",
        use_cpu=True,
    )
    
    # SFTTrainer requires processing_class instead of tokenizer in newer versions
    try:
        trainer = SFTTrainer(
            model=peft_model,
            processing_class=tokenizer,
            args=training_args,
            train_dataset=formatted_dataset,
        )
        print("SFTTrainer constructed successfully! The dataset and model are SFT-ready.")
    except Exception as e:
        print(f"Failed to construct SFTTrainer: {e}")
        
    print("\n=== M2-B Smoke Test Complete ===")
    
if __name__ == "__main__":
    main()
