import os
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

load_dotenv()

# GGUF formatında hazır nicelenmiş model deposu
repo_id = "bartowski/Llama-3.2-1B-Instruct-GGUF"
filename = "Llama-3.2-1B-Instruct-Q4_K_M.gguf"

print(f"İndiriliyor: {filename}")
model_path = hf_hub_download(repo_id=repo_id, filename=filename)
print(f"\nModel indirildi: {model_path}")