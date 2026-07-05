import os
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer


load_dotenv()

model_name = "meta-llama/Llama-3.2-1B"

print("=== tokenizer indiriliyor ===")
tokenizer = AutoTokenizer.from_pretrained(model_name)

print("=== model indiriliyor===")
model= AutoModelForCausalLM.from_pretrained(model_name)

print("\n --- model boyutu hesaplanıyor---")
num_params=sum(p.numel() for p in model.parameters())
size_mb = num_params * 4 / (1024 ** 2)
print(f" toplam parametre sayısı : {num_params:,}")
print(f"tahmini boyut (fp32):{size_mb:.2f} MB ({size_mb/1024:.2f} GB) ")

print ("\n *** test üretimi---")
prompt = "artificial intelligence is"
inputs = tokenizer(prompt, return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=30, do_sample=False)
print(tokenizer.decode(output[0], skip_special_tokens=True))
