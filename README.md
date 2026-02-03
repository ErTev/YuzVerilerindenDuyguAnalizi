README_MD = """
# Yüzden Duygu Analizi (Facial Emotion Analysis)

Bu proje, Bilgisayar Mühendisliği lisans programında yer alan **Örüntü Tanıma** dersi kapsamında geliştirilmiştir. Çalışmada, yüz görüntülerinden bireylerin duygusal durumlarının otomatik olarak sınıflandırılması amaçlanmıştır. Proje, veri seti hazırlama aşamasından başlayarak model eğitimi ve lokal sistem entegrasyonuna kadar uzanan uçtan uca bir yapıya sahiptir.

---

## Proje Amacı

Bu çalışmanın amacı, yüz ifadelerindeki görsel örüntülerden yararlanarak duygu sınıflandırması yapabilen bir sistem geliştirmektir. Problem, bir yüz görüntüsünün önceden tanımlanmış duygu sınıflarından yalnızca birine atanması olarak ele alınmıştır. Çalışma boyunca örüntü tanıma ve derin öğrenme derslerinde öğrenilen kavramların pratikte uygulanması hedeflenmiştir.

---

## Kullanılan Yöntem

Projede çok sınıflı görüntü sınıflandırma yaklaşımı kullanılmıştır. Model mimarisi olarak Vision Transformer (ViT) tercih edilmiştir. Model, ImageNet veri seti üzerinde önceden eğitilmiş ağırlıklar kullanılarak transfer learning yöntemiyle eğitilmiştir.

- Model: Vision Transformer (vit-base-patch16-224)
- Eğitim ortamı: Google Colab (GPU destekli)
- Derin öğrenme: PyTorch, HuggingFace Transformers
- Görüntü işleme: OpenCV, Pillow
- Arayüz: Streamlit

---

## Duygu Sınıfları

Model aşağıdaki duygu sınıfları için eğitilmiştir:

- dogal
- igrenc
- kizgin
- korku
- mutlu
- sasirma
- uzgun

---

## Proje Klasör Yapısı

DUYGU_ANALIZI_PROJESI/
├── app.py
├── inputs/
│   ├── images/
│   ├── videos/
│   └── webcam/
├── models/
│   └── vit_duygu_model/
├── utils/
│   ├── model_loader.py
│   ├── predictor.py
│   ├── metrics.py
│   └── video_utils.py
├── outputs/
│   ├── processed_images/
│   ├── processed_videos/
│   ├── metrics/
│   └── logs/
└── requirements.txt

---

## Kurulum

Gerekli kütüphanelerin kurulumu için:

pip install -r requirements.txt

Alternatif olarak:

pip install torch torchvision transformers opencv-python pillow streamlit scikit-learn matplotlib

---

## Model Dosyaları

Eğitim sonrası oluşturulan vit_duygu_model klasörü aşağıdaki dizinde bulunmalıdır:

models/vit_duygu_model/

Bu klasör aşağıdaki dosyaları içermelidir:
- pytorch_model.bin
- config.json
- preprocessor_config.json
- classes.json

---

## Uygulamayı Çalıştırma

Streamlit arayüzünü başlatmak için:

streamlit run app.py

Uygulama üzerinden fotoğraf, video ve webcam girdileri ile duygu analizi yapılabilmektedir.

---

## Video İşleme Notu

Video işleme sırasında OpenCV ile AVI formatı ara çıktı olarak kullanılır. FFmpeg mevcutsa çıktı MP4 formatına dönüştürülür. FFmpeg bulunmayan sistemlerde işlenmiş video indirilebilir olarak sunulur.

---

## Değerlendirme

Model, doğrulama verisi üzerinde yaklaşık %89.5 doğruluk elde etmiştir. Veri setindeki sınıf dengesizliği, özellikle az örnekli sınıflarda performansı sınırlamıştır. Fotoğraf girdilerinde model daha kararlı sonuçlar üretirken, video ve webcam senaryolarında yüz tespiti başarısı sonuçları doğrudan etkilemiştir.

---

## Not

Bu proje akademik amaçlı bir ders projesidir şimdilik ticari kullanım hedeflenmemiştir.

---

## Geliştirici
Ertuğrul EVLİYAOĞLU (ErTev)
Bölüm: Bilgisayar Mühendisliği (Lisans)  
Ders: Örüntü Tanıma
"""
