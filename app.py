import streamlit as st
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from pathlib import Path
import subprocess
import shutil

from utils.model_loader import load_model
from utils.predictor import predict_frame
from utils.metrics import Metrics

# VIDEO YARDIMCI FONKSİYONLAR 
def video_okunabiliyor_mu(path: str) -> bool: # open cv vıdeoyu acabılıyormu
    cap = cv2.VideoCapture(path)
    ok = cap.isOpened()
    cap.release()
    return ok


def web_uyumlu_mu(path: str) -> bool:#avi ve mkv de sorun cıkıyor
    # Tarayıcı için en güvenlisi mp4
    return path.lower().endswith(".mp4")


def ffmpeg_var_mi() -> bool: # vıdeoyu webe uygun hale getırmek ıcın sorguama
    return shutil.which("ffmpeg") is not None


def ffmpeg_ile_mp4e_donustur(input_path: str, output_path: str) -> bool:
    """
    MP4 (H264) + yuv420p + faststart => Streamlit/tarayıcı uyumlu.
    """
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-crf", "23",
        "-preset", "veryfast",
        output_path
    ]
    try:# ffmpeg çalıştı mı, video gerçekten üretildi mi
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print("[FFMPEG] HATA:", r.stderr[-500:])
            return False
        return os.path.exists(output_path) and os.path.getsize(output_path) > 0
    except Exception as e:
        print("[FFMPEG] Exception:", e)
        return False


def videoyu_aviye_donustur(input_path: str, output_dir: str) -> str:
    """
    Her ortamda yazılabilen güvenli ara format: AVI + MJPG
    """
    cap = cv2.VideoCapture(input_path)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25 # frame sayısını 25e sabıtler 
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) # cozzunurluk yazar
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = os.path.join(output_dir, f"converted_{Path(input_path).stem}.avi") # mp4 u avi formatına donusturur

    writer = cv2.VideoWriter(
        out_path,
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (w, h)
    )

    frame_idx = 0
    while True:
        ret, frame = cap.read() # et=true donerse kare var ıslemeye devam
        if not ret: # ret=false ıse vıdeo bıttı 
            break
        frame_idx += 1
        writer.write(frame)

    cap.release() # vıdeo dosyası bos oynatma penceresı vermesın veya kılııtlnmesın
    writer.release()

    print(f"[VIDEO] Dönüştürme bitti (AVI): {out_path} | frame={frame_idx}")
    return out_path


def st_video_guvenli_goster(video_path: str, title: str = "Video"):
    """
    Streamlit bazen path ile cache sorunları çıkarabiliyor.
    En sağlam yol bytes olarak verip her seferinde yeniletmek.
    bazen oncekı dosya yolunu goruyor cachedekı vıdeoyu oynatıyor bunun onune gecer
    """
    st.markdown(f"### {title}")
    if not os.path.exists(video_path) or os.path.getsize(video_path) == 0:
        st.error(f"❌ Video dosyası yok veya boş: {video_path}")
        return

    with open(video_path, "rb") as f: # vıdeo dosya yolu olarak degıl byte olarak okunur
        data = f.read() # bu nedenle sıstem data geldı mı dıye kontrol eder ve onu ceker 
    st.video(data) # 


# KLASÖRLER
INPUT_VIDEO_DIR = "inputs/videos"
OUTPUT_VIDEO_DIR = "outputs/processed_videos"

os.makedirs(INPUT_VIDEO_DIR, exist_ok=True)
os.makedirs(OUTPUT_VIDEO_DIR, exist_ok=True)

# MODEL
model, processor, classes, device = load_model("models/vit_duygu_model")

# YÜZ TESPİTİ
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# UI
st.set_page_config(page_title="Duygu Analizi", layout="wide")
st.title("🎭 Duygu Analizi Sistemi")

tab1, tab2, tab3, tab4 = st.tabs([
    "📷 Fotoğraf",
    "🎥 Video",
    "🎦 Webcam",
    "📊 Metrikler"
])

# FOTOĞRAF
with tab1:
    img_file = st.file_uploader("Fotoğraf yükle", type=["jpg", "png", "jpeg"])
   
   #emınlık
    threshold = st.slider("Confidence (Foto)", 0.0, 0.9, 0.6, 0.05)

    if img_file and st.button("📌 Fotoğrafı İşle"):# fotograf yuklendı mı
        img = cv2.imdecode(# pıxelleme ıslemı yapılır BGR(Opencv formatı) kodlu goruntu uretır
            np.frombuffer(img_file.read(), np.uint8),# verıyı dızıye cevırır opencv ıcın 0-255 aralıgı
            cv2.IMREAD_COLOR
        )

        col1, col2 = st.columns(2)#ekranı boler 
        with col1:
            st.image(img, channels="BGR", caption="Orijinal")

        label, conf = predict_frame(
            img, model, processor, classes, device, threshold
        )

        if label: # model emınse yazar
            cv2.putText(
                img, f"{label} ({conf:.2f})",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 255, 0), 2
            )

        with col2:
            st.image(img, channels="BGR", caption="İşlenmiş")

# VIDEO ÇÖZÜM: AVI üret -> MP4'e çevir -> UI'da MP4 göster
with tab2:
    video_file = st.file_uploader("Video yükle", type=["mp4", "avi", "mov", "mkv"])
    threshold = st.slider("Confidence (Video)", 0.0, 0.9, 0.5, 0.05)

    if video_file:#streamlıt byte verır opencv dosya yolu ıster bu nednele donusum yapılır 
        input_path = os.path.join(INPUT_VIDEO_DIR, video_file.name)
        with open(input_path, "wb") as f:
            f.write(video_file.read())

        print(f"[VIDEO] Yüklendi: {input_path}")

        if not video_okunabiliyor_mu(input_path):
            st.error("❌ Video okunamıyor (OpenCV açamadı)")
            st.stop()

        # Yüklenen video önizleme (web uyumlu değilse bile bazen oynatabilir) Ama garanti değil. Yine de göstericem.
        st_video_guvenli_goster(input_path, "🎬 Yüklenen Video (Önizleme)")

        if st.button("📌 Videoyu İşle"):
            st.info("⏳ Video işleniyor... Konsolu takip et.")
            print(f"[VIDEO] İşlem başladı: {input_path}")

            # 1) İşleme giriş videosunu belirle: web uyumlu değilse AVI'ye çevirir
            if web_uyumlu_mu(input_path):
                final_input = input_path
                print("[VIDEO] Girdi MP4 → direkt okunacak")
            else:
                print("[VIDEO] Girdi MP4 değil → önce AVI'ye dönüştürülüyor")
                final_input = videoyu_aviye_donustur(input_path, INPUT_VIDEO_DIR)

            cap = cv2.VideoCapture(final_input)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            print(f"[VIDEO] Toplam frame: {total} | fps={fps} | size={w}x{h}")

            # 2) OpenCV ile güvenli ara çıktı: AVI (MJPG)
            out_avi = os.path.join(OUTPUT_VIDEO_DIR, f"processed_{Path(final_input).stem}.avi")
            writer = cv2.VideoWriter(out_avi, cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))

            metrics = Metrics()
            idx = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                idx += 1

                if idx == 1 or idx % 25 == 0:
                    print(f"[VIDEO] İşleniyor: {idx}/{total}")

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)# yuzu gri oalrak ısleme yapar
                faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))

                if len(faces) > 0:
                    x, y, wf, hf = max(faces, key=lambda b: b[2] * b[3])
                    face = frame[y:y+hf, x:x+wf]

                    label, conf = predict_frame(face, model, processor, classes, device, threshold)
                    metrics.update(label) #  yüz -> model -> duygu tahmını

                    if label:# etıketleme ıslemı 
                        cv2.rectangle(frame, (x, y), (x+wf, y+hf), (0, 255, 0), 2)
                        cv2.putText(
                            frame,
                            f"{label} ({conf:.2f})",
                            (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 255, 0), 2
                        )

                writer.write(frame) # işlenmıs kare

            cap.release()# dosya acılamamazlık yapmasın hata almayalım 
            writer.release()

            print(f"[VIDEO] AVI çıktı bitti: {out_avi} | frame={idx}")

            # 3) UI için GARANTİ MP4'e çevir (FFmpeg varsa) cunku avı acılmasada MP4 acılır
            out_mp4 = os.path.join(OUTPUT_VIDEO_DIR, f"processed_{Path(final_input).stem}.mp4")

            if ffmpeg_var_mi():
                st.info("🎯 Tarayıcı uyumu için MP4'e dönüştürülüyor (FFmpeg)...")
                print("[VIDEO] FFmpeg bulundu → MP4'e çevriliyor")

                ok = ffmpeg_ile_mp4e_donustur(out_avi, out_mp4)
                if ok:
                    print(f"[VIDEO] MP4 hazır: {out_mp4}")
                    st.success("✅ İşlem tamamlandı (MP4 hazır)")
                    st_video_guvenli_goster(out_mp4, "🎭 İşlenmiş Video (MP4 - Garantili)")
                else:
                    st.warning("⚠️ MP4 dönüşümü başarısız. AVI indirilebilir.")
                    print("[VIDEO] MP4 dönüşümü başarısız, AVI kalacak")
                    st_video_guvenli_goster(out_avi, "🎭 İşlenmiş Video (AVI - Tarayıcıda açılmayabilir)")
                    with open(out_avi, "rb") as f:
                        st.download_button("📥 İşlenmiş AVI indir", f.read(), file_name=Path(out_avi).name)
            else:
                st.error("❌ FFmpeg yok. Tarayıcıda garanti oynatmak için FFmpeg gerekli.")
                st_video_guvenli_goster(out_avi, "🎭 İşlenmiş Video (AVI - Tarayıcıda açılmayabilir)")
                with open(out_avi, "rb") as f:
                    st.download_button("📥 İşlenmiş AVI indir", f.read(), file_name=Path(out_avi).name)

            st.session_state["metrics"] = metrics # metrıklerı sayıp kac duygu varsa grafıkler

# # WEBCAM 
# with tab3:
#     threshold = st.slider("Confidence (Webcam)", 0.0, 0.9, 0.6, 0.05)
#     start = st.button("Webcam Başlat")

#     frame_box = st.empty()
#     info_box = st.empty()

#     if start:
#         cap = cv2.VideoCapture(0)
#         metrics = Metrics()
#         st.session_state["metrics"] = metrics

#         while cap.isOpened():
#             ret, frame = cap.read()
#             if not ret:
#                 break

#             label, conf = predict_frame(frame, model, processor, classes, device, threshold)
#             metrics.update(label)

#             if label:
#                 cv2.putText(
#                     frame, f"{label} ({conf:.2f})",
#                     (20, 40),
#                     cv2.FONT_HERSHEY_SIMPLEX, 1,
#                     (0, 255, 0), 2
#                 )
#                 info_box.success(f"{label} ({conf:.2f})")
#             else:
#                 info_box.info("Belirsiz")

#             frame_box.image(frame, channels="BGR")

#         cap.release()




# WEBCAM 
with tab3:
    threshold = st.slider("Confidence (Webcam)", 0.0, 0.9, 0.6, 0.05)

    col_start, col_stop = st.columns(2)
    with col_start:
        start = st.button("▶️ Webcam Başlat")
    with col_stop:
        stop = st.button("⛔ Webcam Durdur")

    frame_box = st.empty() # kamera goruntusu guncellenır
    info_box = st.empty() # anlık duygu metnı olusur
    chart_box = st.empty() # canlı duygu dagılım grafıgı cızıkır

    # session_state (resetleme bılgısını tutar) kontrol bayrağı
    if "webcam_running" not in st.session_state:
        st.session_state["webcam_running"] = False# ılk calıstıgında 

    if start:# kullanıcı webcam tusuna bastı
        st.session_state["webcam_running"] = True
        metrics = Metrics()
        st.session_state["metrics"] = metrics # her eynı webcam baslatma yenı oturum analamına gelır
                                                # bu nedenle eskı analızler sılınır
        cap = cv2.VideoCapture(0) # varsayılan kamera
        idx = 0 # ıslenecek karelerı sayacak degısken tanımlaması

        while cap.isOpened() and st.session_state["webcam_running"]:# kamera acık mı
            ret, frame = cap.read() # anlık goruntu
            if not ret: # hata varsa
                break # cık 

            idx += 1 # kare ıslendıkce artar

            label, conf = predict_frame( # (mutlu, 0.73) gıbı bısey doner ıslemlerden sonra 
                frame, model, processor, classes, device, threshold
            )
            metrics.update(label) # label varsa duyguyu arttırr metrıc ıcın

            if label:
                cv2.putText(# etıket
                    frame, f"{label} ({conf:.2f})",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 255, 0), 2
                )
                info_box.success(f"{label} ({conf:.2f})") # etıket sonucu
            else:
                info_box.info("Belirsiz")

            frame_box.image(frame, channels="BGR") # ekran sureklı yenılenır canlı yayın hıssı verır

            # 🔴 CANLI METRİK GRAFİĞİ (her 10 frame'de bir)
            if idx % 10 == 0:
                data = metrics.counter # x eksenı etıket ısımlerı, y eksenı kac kez goruldu grafık ıcın 
                if data:
                    fig, ax = plt.subplots(figsize=(4, 3))
                    ax.bar(data.keys(), data.values())
                    ax.set_title("Canlı Duygu Dağılımı", fontsize=10)
                    chart_box.pyplot(fig)
                    plt.close(fig)

        cap.release()

    if stop:
        st.session_state["webcam_running"] = False
        info_box.warning("⛔ Webcam durduruldu")










# METRİKLER
with tab4:
    if "metrics" in st.session_state:
        data = st.session_state["metrics"].counter
        if data:
            fig, ax = plt.subplots(figsize=(4, 3))
            ax.bar(data.keys(), data.values())
            ax.set_title("Duygu Dağılımı", fontsize=10)
            st.pyplot(fig, use_container_width=False)
        else:
            st.info("Henüz veri yok.")
    else:
        st.info("Henüz veri yok.")
