import os
from dotenv import load_dotenv
from huggingface_hub import login

# .env dosyasındaki değişkenleri yükle
load_dotenv()
hf_token = os.getenv("HF_TOKEN")

if hf_token is None:
    print("HATA: HF_TOKEN bulunamadı. .env dosyasını kontrol et.")
else: 
    print("Token başarıyla okundu, giriş yapılıyor..")
    login(token=hf_token)
    print("Hugging face e başarıyla giriş yapıldı")