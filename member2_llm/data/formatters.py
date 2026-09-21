def alpaca_formatter(example: dict) -> dict:
    """
    Model-independent formatter for Alpaca dataset examples.
    Creates a 'text' field containing the formatted prompt.
    """
    instruction = example.get("instruction", "").strip()
    input_text = example.get("input", "").strip()
    output = example.get("output", "").strip()
    
    if input_text:
        formatted_text = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output}"
    else:
        formatted_text = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
        
    return {"text": formatted_text}
