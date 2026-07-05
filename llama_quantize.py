import os
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import time

load_dotenv()
model_name = "meta-llama/Llama-3.2-1B"

tokenizer = AutoTokenizer.from_pretrained(model_name)

# --- FP32 model ---
print("=== FP32 model yükleniyor ===")
model_fp32 = AutoModelForCausalLM.from_pretrained(model_name)
params = sum(p.numel() for p in model_fp32.parameters())
size_fp32 = params * 4 / (1024 ** 2)
print(f"FP32 boyutu: {size_fp32:.2f} MB")

# --- INT8 model ---
print("\n=== INT8 model yükleniyor ===")
quant_config = BitsAndBytesConfig(load_in_8bit=True)
model_int8 = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=quant_config,
    device_map="cpu"
)

def get_model_size_mb(model):
    total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    return total_bytes / (1024 ** 2)

size_int8 = get_model_size_mb(model_int8)
print(f"INT8 gerçek boyutu: {size_int8:.2f} MB")
print(f"Küçülme oranı: {size_fp32 / size_int8:.2f}x")

# --- Hız ve kalite karşılaştırması ---
prompt = "The future of mobile technology is"
inputs = tokenizer(prompt, return_tensors="pt")

print("\n=== FP32 üretimi ===")
start = time.time()
output_fp32 = model_fp32.generate(**inputs, max_new_tokens=40, do_sample=False)
elapsed_fp32 = time.time() - start
text_fp32 = tokenizer.decode(output_fp32[0], skip_special_tokens=True)
print(text_fp32)
print(f"Süre: {elapsed_fp32:.2f} saniye")

print("\n=== INT8 üretimi ===")
start = time.time()
output_int8 = model_int8.generate(**inputs, max_new_tokens=40, do_sample=False)
elapsed_int8 = time.time() - start
text_int8 = tokenizer.decode(output_int8[0], skip_special_tokens=True)
print(text_int8)
print(f"Süre: {elapsed_int8:.2f} saniye")