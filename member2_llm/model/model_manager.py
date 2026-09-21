import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer
from peft import get_peft_model, PeftConfig, PeftModel

class ModelManager:
    def __init__(self, model_name_or_path: str, dtype: str = "float32"):
        self.model_name_or_path = model_name_or_path
        self.dtype = getattr(torch, dtype, torch.float32)
        
    def load_tokenizer(self) -> PreTrainedTokenizer:
        tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer
        
    def load_base_model(self) -> PreTrainedModel:
        model = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            torch_dtype=self.dtype,
            device_map="auto" if torch.cuda.is_available() else None
        )
        return model
        
    def apply_lora(self, model: PreTrainedModel, lora_config: PeftConfig) -> PeftModel:
        peft_model = get_peft_model(model, lora_config)
        return peft_model
        
    def generate_text(self, model, tokenizer, prompt: str, max_new_tokens: int = 20) -> str:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)
        return tokenizer.decode(outputs[0], skip_special_tokens=True)
