import json
import torch
from transformers import ViTForImageClassification, ViTImageProcessor

def load_model(model_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # GPU yoksa CPU


    # MODEL (AĞIRLIKLAR)
    model = ViTForImageClassification.from_pretrained(
        model_path,#config.json dosyasnı okur agırlıkları ceker (Modelı yukler)
        torch_dtype=torch.float32,
        low_cpu_mem_usage=False # MOdelı yukerkeN nasıl yukeyeyım?      
    )
    model.to(device)
    model.eval() #Öğrenme yok tahmin varrr


    processor = ViTImageProcessor.from_pretrained( # modelı normalıze eder ısler sayısal metrıkelre cevırır
        "google/vit-base-patch16-224" 
    )


    with open(f"{model_path}/classes.json", "r", encoding="utf-8") as f: # sııf sırasını okur 
        classes = json.load(f)

    print("✅ Model yüklendi")
    print("📌 Device:", device)
    print("📌 Classes:", classes)

    return model, processor, classes, device
