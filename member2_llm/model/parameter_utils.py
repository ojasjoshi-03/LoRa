import torch
from transformers import PreTrainedModel
from peft import PeftModel

def get_parameter_statistics(model: PreTrainedModel):
    total_params = 0
    trainable_params = 0
    
    for name, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
            
    trainable_percentage = 100 * trainable_params / total_params if total_params > 0 else 0
    
    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "trainable_percentage": trainable_percentage
    }

def verify_freezing_and_lora(model: PeftModel):
    base_model_trainable = 0
    lora_trainable = 0
    lora_modules_count = 0
    
    for name, param in model.named_parameters():
        if "lora" in name.lower():
            if param.requires_grad:
                lora_trainable += param.numel()
            lora_modules_count += 1
        else:
            if param.requires_grad:
                base_model_trainable += param.numel()
                
    return {
        "base_model_trainable": base_model_trainable,
        "base_model_frozen_pass": base_model_trainable == 0,
        "lora_trainable": lora_trainable,
        "lora_trainable_pass": lora_trainable > 0,
        "lora_modules_detected": lora_modules_count
    }
