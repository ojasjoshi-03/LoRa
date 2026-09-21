from peft import LoraConfig, TaskType

def create_lora_config(r: int = 8, alpha: int = 16, dropout: float = 0.05, target_modules: list = None) -> LoraConfig:
    if target_modules is None:
        target_modules = ["c_attn"]
        
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules
    )
