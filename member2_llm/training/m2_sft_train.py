import yaml
import time
import torch
import os
import sys
import json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from trl import SFTTrainer, SFTConfig
from data.dataset_manager import DatasetManager
from data.formatters import alpaca_formatter
from model.model_manager import ModelManager
from model.lora_config import create_lora_config
from model.parameter_utils import get_parameter_statistics

def main():
    print("=== M2-C SFT Training ===")
    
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
    lora_config = create_lora_config(
        r=lora_params["r"],
        alpha=lora_params["alpha"],
        dropout=lora_params["dropout"],
        target_modules=lora_params["target_modules"]
    )
    
    peft_model = manager.apply_lora(model, lora_config)
    
    # Record parameter stats
    stats = get_parameter_statistics(peft_model)
    print(f"Total params: {stats['total_parameters']}")
    print(f"Trainable params: {stats['trainable_parameters']}")
    print(f"Trainable percentage: {stats['trainable_percentage']:.4f}%")
    
    print("\n3. Loading Dataset")
    dataset_manager = DatasetManager("tatsu-lab/alpaca", split="train[:100]")
    dataset = dataset_manager.load()
    num_examples = len(dataset)
    print(f"Loaded {num_examples} examples.")
    
    print("\n4. Formatting Dataset")
    formatted_dataset = dataset_manager.format_dataset(alpaca_formatter)
    
    print("\n5. Running SFT Training")
    output_dir = "outputs/sft/checkpoints"
    os.makedirs(output_dir, exist_ok=True)
    
    max_steps = 1
    batch_size = 1
    learning_rate = 2e-4
    
    training_args = SFTConfig(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        max_steps=max_steps,
        learning_rate=learning_rate,
        dataset_text_field="text",
        max_length=128,
        use_cpu=not torch.cuda.is_available(),
        logging_steps=1,
        save_strategy="no",
        report_to="none",
    )
    
    trainer = SFTTrainer(
        model=peft_model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=formatted_dataset,
    )
    
    start_time = time.time()
    train_result = trainer.train()
    end_time = time.time()
    
    training_time = end_time - start_time
    final_loss = train_result.metrics.get("train_loss", -1.0)
    train_steps = train_result.global_step
    
    print(f"Training completed in {training_time:.2f} seconds.")
    print(f"Final training loss: {final_loss:.4f}")
    
    print("\n6. Saving LoRA Adapter")
    adapter_dir = "outputs/adapters/m2_sft_adapter"
    os.makedirs(adapter_dir, exist_ok=True)
    trainer.model.save_pretrained(adapter_dir)
    
    adapter_config_path = os.path.join(adapter_dir, "adapter_config.json")
    adapter_model_path = os.path.join(adapter_dir, "adapter_model.safetensors")
    
    adapter_size_bytes = os.path.getsize(adapter_model_path) if os.path.exists(adapter_model_path) else 0
    adapter_size_mb = adapter_size_bytes / (1024 * 1024)
    
    print(f"Adapter saved to: {adapter_dir}")
    print(f"Adapter size: {adapter_size_mb:.2f} MB")
    
    print("\n7. Reloading Adapter for Verification")
    base_model = manager.load_base_model()
    reloaded_model = PeftModel.from_pretrained(base_model, adapter_dir)
    
    print("\n8. Running Inference Verification")
    test_prompt = "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\nWhat are the primary colors?\n\n### Response:\n"
    
    inputs = tokenizer(test_prompt, return_tensors="pt").to(reloaded_model.device)
    outputs = reloaded_model.generate(**inputs, max_new_tokens=20)
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    print("--- Inference Output ---")
    print(generated_text)
    print("------------------------")
    
    # Dump metrics to a json file to be read by the agent
    metrics = {
        "num_examples": num_examples,
        "max_steps": max_steps,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "training_steps": train_steps,
        "training_time_seconds": training_time,
        "final_train_loss": final_loss,
        "total_parameters": stats['total_parameters'],
        "trainable_parameters": stats['trainable_parameters'],
        "trainable_percentage": stats['trainable_percentage'],
        "adapter_size_mb": adapter_size_mb,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "adapter_dir": adapter_dir,
        "generated_text": generated_text
    }
    
    with open("training_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
        
    print("\n=== M2-C SFT Training Complete ===")

if __name__ == "__main__":
    main()
