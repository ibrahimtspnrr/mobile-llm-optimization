from llama_cpp import Llama
import time
import os

# Model dosyalarının bulunduğu ana klasör (Hugging Face cache'i)
cache_base = os.path.expanduser(
    r"~\.cache\huggingface\hub\models--bartowski--Llama-3.2-1B-Instruct-GGUF\snapshots"
)

# Snapshot klasörünün adını otomatik bul (hash isimli olduğu için)
snapshot_folder = os.listdir(cache_base)[0]
model_dir = os.path.join(cache_base, snapshot_folder)

models = {
    "Q4_K_M": "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
    "Q5_K_M": "Llama-3.2-1B-Instruct-Q5_K_M.gguf",
    "Q8_0": "Llama-3.2-1B-Instruct-Q8_0.gguf",
}

prompt = "The future of mobile technology is"

results = []

for name, filename in models.items():
    model_path = os.path.join(model_dir, filename)

    if not os.path.exists(model_path):
        print(f"UYARI: {filename} bulunamadı, atlanıyor.")
        continue

    print(f"\n{'='*50}")
    print(f"Test ediliyor: {name}")
    print(f"{'='*50}")

    file_size_mb = os.path.getsize(model_path) / (1024 ** 2)

    start = time.time()
    llm = Llama(model_path=model_path, n_ctx=512, verbose=False)
    load_time = time.time() - start

    start = time.time()
    output = llm(prompt, max_tokens=40, echo=False)
    gen_time = time.time() - start

    text = output["choices"][0]["text"]

    print(f"Dosya boyutu: {file_size_mb:.2f} MB")
    print(f"Yükleme süresi: {load_time:.2f} s")
    print(f"Üretim süresi: {gen_time:.2f} s")
    print(f"Çıktı: {text}")

    results.append({
        "name": name,
        "size_mb": file_size_mb,
        "load_time": load_time,
        "gen_time": gen_time,
        "text": text
    })

    del llm  # belleği temizle, bir sonraki modele geç

# --- Özet Tablo ---
print(f"\n\n{'='*70}")
print("ÖZET TABLO")
print(f"{'='*70}")
print(f"{'Model':<10} {'Boyut (MB)':<12} {'Yükleme (s)':<12} {'Üretim (s)':<12}")
for r in results:
    print(f"{r['name']:<10} {r['size_mb']:<12.2f} {r['load_time']:<12.2f} {r['gen_time']:<12.2f}")