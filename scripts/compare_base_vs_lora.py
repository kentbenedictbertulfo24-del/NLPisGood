
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "distilgpt2"
ADAPTER_PATH = "checkpoints/lora_cebuano_adapter"

device = torch.device("cpu")

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.eos_token

print("Loading original DistilGPT2...")
base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
base_model.to(device)
base_model.eval()

print("Loading DistilGPT2 with LoRA...")
lora_base = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
lora_model = PeftModel.from_pretrained(lora_base, ADAPTER_PATH)
lora_model.to(device)
lora_model.eval()

prompts = [
    "Kumusta ka",
    "Ang komunidad sa Sugbo nagtinabangay aron",
    "Sa panahon sa kusog nga ulan, kinahanglan nga"
]

def generate(model, prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=40,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id
        )

    return tokenizer.decode(output[0], skip_special_tokens=True)

for prompt in prompts:
    print("\n" + "=" * 70)
    print("PROMPT:", prompt)

    print("\n[ORIGINAL DISTILGPT2]")
    print(generate(base_model, prompt))

    print("\n[DISTILGPT2 + LORA]")
    print(generate(lora_model, prompt))

print("\nComparison completed.")
