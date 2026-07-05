from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

model_name="gpt2"
# --- 1. Normal (FP32) modeli yükle ---
print("===FP32 model yükleniyor ===")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model_fp32 = AutoModelForCausalLM.from_pretrained(model_name)

params_fp32 = sum(p.numel() for p in model_fp32.parameters())
size_fp32= params_fp32 * 4 / (1024 ** 2 )
print(f"FP32 boyutu: {size_fp32:.2f}MB")

# --- 2. INT8 nicelenmiş modeli yükle ---

print("\n=== INT8 model yükleniyor ===")
quant_config = BitsAndBytesConfig(load_in_8bit=True)

model_int8 = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=quant_config,
    device_map="cpu"
)


print("INT8 model başarıyla yüklendi.")


# --- 3. INT8 modelin gerçek boyutunu ölç ---
def get_model_size_mb(model):
    total_bytes=0
    for param in model.parameters():
        total_bytes+= param.numel() * param.element_size()
    return total_bytes / (1024**2)

size_int8 = get_model_size_mb(model_int8)
print(f"\nINT8 gerçek boyutu: {size_int8:.2f} MB")
print(f"küçülme oranı : {size_fp32/ size_int8:.1f}x")

# --- 4. İki modelin çıktısını karşılaştır ---
prompt ="artificial intelligence is"
inputs = tokenizer (prompt, return_tensors="pt")

print("\n=== FP32 çıktısı===")
output_fp32 = model_fp32.generate(**inputs, max_new_tokens=30, do_sample= False)
print(tokenizer.decode(output_fp32[0], skip_special_tokens=True))


print("\n=== INT8 çıktısı ===")
output_int8 = model_int8.generate(**inputs, max_new_tokens=30, do_sample=False)
print(tokenizer.decode(output_int8[0],skip_special_tokens=True))