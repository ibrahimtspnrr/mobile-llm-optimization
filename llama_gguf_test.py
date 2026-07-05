from llama_cpp import Llama
import time

model_path = r"C:\Users\HOME\.cache\huggingface\hub\models--bartowski--Llama-3.2-1B-Instruct-GGUF\snapshots\067b946cf014b7c697f3654f621d577a3e3afd1c\Llama-3.2-1B-Instruct-Q4_K_M.gguf"

print("=== Model yükleniyor ===")
start = time.time()
llm = Llama(model_path=model_path, n_ctx=512, verbose=False)
load_time = time.time() - start
print(f"Yükleme süresi: {load_time:.2f} saniye")

print("\n=== Metin üretiliyor ===")
prompt = "The future of mobile technology is"

start = time.time()
output = llm(prompt, max_tokens=40, echo=True)
gen_time = time.time() - start

print(output["choices"][0]["text"])
print(f"\nÜretim süresi: {gen_time:.2f} saniye")