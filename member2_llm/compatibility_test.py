import torch
from transformers import GPT2Config, AutoModelForCausalLM, TrainingArguments, AutoTokenizer
from datasets import Dataset

try:
    print("Testing TRL SFTTrainer compatibility...")
    from trl import SFTTrainer
    print("Successfully imported SFTTrainer from trl")
    
    # Initialize a tiny random GPT-2 model
    config = GPT2Config(n_layer=1, n_head=1, n_embd=8, vocab_size=50257)
    model = AutoModelForCausalLM.from_config(config)
    
    # Dummy dataset
    data = {"text": ["This is a test document.", "Another test document."]}
    dataset = Dataset.from_dict(data)
    
    # Real tokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    training_args = TrainingArguments(
        output_dir="./tmp_test_output",
        per_device_train_batch_size=1,
        max_steps=1,
    )
    
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        train_dataset=dataset,
    )
    
    print("Successfully constructed SFTTrainer")
    
except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"Error during test: {e}")
