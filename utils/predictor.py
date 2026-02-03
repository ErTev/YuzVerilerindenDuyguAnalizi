import torch
import cv2

def predict_frame(frame, model, processor, classes, device, threshold):
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) #RGB donusumu yapr

    inputs = processor( # goruntuyu normalıze eder 224x224 ,ısık,RGB, gıbı sonrada sayısal verı doner 
        images=image,
        return_tensors="pt"
    )

    
    inputs = {k: v.to(device) for k, v in inputs.items()} #model nerdeyse verıelrı oraya tasır bız Colabda egıttıgımz ıcın GPU

    with torch.no_grad():# modelı ınceler agırlık guncellemesı yapmaz sadece tahmın
        outputs = model(**inputs)# ıslenmıs cıktıya gore resöı modele sorar 
        probs = torch.softmax(outputs.logits, dim=1)[0] # skorları olasılıga cevırır, sınıfları karsılastırıren yuksek skoru olana gore tahmınler

    conf, idx = torch.max(probs, dim=0) #probs= en guclu olasılık(tahmin edılen sınıf) dim=0 cunku probs artık tek boyutta(lıste yapısında dataframe degıl) 
    conf = conf.item() #torc edılenı floata cevırır

    if conf < threshold:
        return None, conf# modelden emın degılse tahmın yapmaz

    return classes[idx.item()], conf #sınıf,tahmın oranı doner  
