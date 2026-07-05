import os
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

load_dotenv()

repo_id = "bartowski/Llama-3.2-1B-Instruct-GGUF"

filenames = [
    "Llama-3.2-1B-Instruct-Q5_K_M.gguf",
    "Llama-3.2-1B-Instruct-Q8_0.gguf",
]

for filename in filenames:
    print(f"İndiriliyor: {filename}")
    path = hf_hub_download(repo_id=repo_id, filename=filename)
    print(f"Tamamlandı: {path}\n")