import os

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tenacity import retry, stop_after_attempt, wait_random_exponential

# Frozen Qwen2.5-32B in bfloat16. One 24GB card cannot hold the weights.
# The experiment runners expose physical GPUs 0-3 before this module is imported.
LOCAL_MODEL = os.environ.get("LLM_IWM_QWEN", "")

tokenizer = None
model = None


def _input_device(loaded):
    mapped = getattr(loaded, "hf_device_map", None)
    if mapped:
        first = next(iter(mapped.values()))
        if isinstance(first, int):
            return torch.device(f"cuda:{first}")
        if isinstance(first, str) and first.startswith("cuda"):
            return torch.device(first)
    device = getattr(loaded, "device", None)
    if device is not None and str(device) != "meta":
        return device
    return next(loaded.parameters()).device


def ensure_loaded():
    global tokenizer, model
    if model is not None:
        return tokenizer, model
    if not LOCAL_MODEL:
        raise RuntimeError("Set LLM_IWM_QWEN to a local Qwen2.5-32B directory. The weights are not distributed with this code.")
    print(f"Loading {LOCAL_MODEL} in bfloat16 on the visible GPUs...")
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL, trust_remote_code=True)
    kwargs = dict(
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    if torch.cuda.is_available():
        kwargs["max_memory"] = {
            i: "20GiB" for i in range(torch.cuda.device_count())
        }
    model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL, **kwargs)
    model.eval()
    print(f"Qwen 设备映射: {getattr(model, 'hf_device_map', None)}")
    return tokenizer, model


@retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
def huggingfaceAPIcall(prompt, max_tokens=512):
    tok, loaded = ensure_loaded()
    messages = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(_input_device(loaded))

    with torch.no_grad():
        outputs = loaded.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )

    generated_ids = outputs[0][inputs.input_ids.shape[1]:]
    return tok.decode(generated_ids, skip_special_tokens=True)
