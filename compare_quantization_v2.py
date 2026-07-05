from llama_cpp import Llama
import time
import os

cache_base = os.path.expanduser(
    r"~\.cache\huggingface\hub\models--bartowski--Llama-3.2-1B-Instruct-GGUF\snapshots"
)
snapshot_folder = os.listdir(cache_base)[0]
model_dir = os.path.join(cache_base, snapshot_folder)

models = {
    "Q4_K_M": "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
    "Q5_K_M": "Llama-3.2-1B-Instruct-Q5_K_M.gguf",
    "Q8_0": "Llama-3.2-1B-Instruct-Q8_0.gguf",
}

# Farklı konularda 5 prompt - daha temsili bir örneklem
prompts = [
    "The future of mobile technology is",
    "Artificial intelligence will change",
    "The best way to learn programming is",
    "Climate change affects the world by",
    "The history of the internet began",
]

MAX_TOKENS = 40
results = []

for name, filename in models.items():
    model_path = os.path.join(model_dir, filename)

    if not os.path.exists(model_path):
        print(f"UYARI: {filename} bulunamadı, atlanıyor.")
        continue

    print(f"\n{'='*60}")
    print(f"Test ediliyor: {name}")
    print(f"{'='*60}")

    file_size_mb = os.path.getsize(model_path) / (1024 ** 2)

    start = time.time()
    llm = Llama(model_path=model_path, n_ctx=512, verbose=False)
    load_time = time.time() - start

    gen_times = []
    tokens_per_sec_list = []

    for i, prompt in enumerate(prompts):
        start = time.time()
        output = llm(prompt, max_tokens=MAX_TOKENS, echo=False)
        gen_time = time.time() - start

        # Gerçekte üretilen token sayısını al
        actual_tokens = output["usage"]["completion_tokens"]
        tps = actual_tokens / gen_time if gen_time > 0 else 0

        gen_times.append(gen_time)
        tokens_per_sec_list.append(tps)

        print(f"  Prompt {i+1}: {gen_time:.2f}s | {tps:.1f} tok/s | \"{prompt[:30]}...\"")

    avg_gen_time = sum(gen_times) / len(gen_times)
    avg_tps = sum(tokens_per_sec_list) / len(tokens_per_sec_list)

    print(f"\n  --> Ortalama üretim süresi: {avg_gen_time:.2f} s")
    print(f"  --> Ortalama hız: {avg_tps:.1f} token/saniye")

    results.append({
        "name": name,
        "size_mb": file_size_mb,
        "load_time": load_time,
        "avg_gen_time": avg_gen_time,
        "avg_tps": avg_tps,
    })

    del llm

# --- Final Özet Tablo ---
print(f"\n\n{'='*80}")
print("FİNAL ÖZET TABLO (5 prompt ortalaması)")
print(f"{'='*80}")
print(f"{'Model':<10} {'Boyut(MB)':<12} {'Yükleme(s)':<12} {'Ort.Süre(s)':<14} {'Ort.Hız(tok/s)':<15}")
for r in results:
    print(f"{r['name']:<10} {r['size_mb']:<12.2f} {r['load_time']:<12.2f} {r['avg_gen_time']:<14.2f} {r['avg_tps']:<15.1f}")