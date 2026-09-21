import pytest
from transformers import AutoTokenizer
from data.dataset_manager import DatasetManager
from data.formatters import alpaca_formatter

def test_alpaca_dataset_selection():
    manager = DatasetManager("tatsu-lab/alpaca", split="train[:100]")
    dataset = manager.load()
    
    # Verify exactly 100 examples are selected
    assert len(dataset) == 100, f"Expected 100 examples, got {len(dataset)}"
    
    # Verify required fields exist
    assert "instruction" in dataset.column_names
    assert "input" in dataset.column_names
    assert "output" in dataset.column_names

def test_alpaca_formatter():
    manager = DatasetManager("tatsu-lab/alpaca", split="train[:100]")
    formatted_dataset = manager.format_dataset(alpaca_formatter)
    
    # Verify 'text' field is created
    assert "text" in formatted_dataset.column_names
    
    # Check formatting of first example
    example = formatted_dataset[0]
    assert "### Instruction:" in example["text"]
    assert "### Response:" in example["text"]
    
    # Ensure no empty examples
    for ex in formatted_dataset:
        assert len(ex["text"].strip()) > 0
        assert "instruction" in ex and ex["instruction"] is not None

def test_tokenizer_processes_formatted_examples():
    manager = DatasetManager("tatsu-lab/alpaca", split="train[:10]") # Use smaller split for quick test
    formatted_dataset = manager.format_dataset(alpaca_formatter)
    
    # Initialize tinyllama tokenizer (or any tokenizer to verify it processes the text)
    # Using TinyLlama tokenizer
    tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=128)
        
    tokenized_dataset = formatted_dataset.map(tokenize_function, batched=True)
    
    assert "input_ids" in tokenized_dataset.column_names
    assert len(tokenized_dataset[0]["input_ids"]) > 0
