from transformers import pipeline
# Küçük bir metin üretme modeli yüklüyoruz
generator = pipeline("text-generation", model="gpt2")
# Modelden bir cümleyi tamamlamasını istiyoruz
result = generator("artificial intelligence is", max_new_tokens=30, num_return_sequences=1)

print(result[0]["generated_text"])

model = generator.model
num_params = sum(p.numel() for p in model.parameters())
print(f"\ntoplam parametre sayısı : {num_params:,}")

size_mb = num_params * 4 / (1024 ** 2)
print(f"tahmini model boyutu (FP32): {size_mb:.2f} MB")
