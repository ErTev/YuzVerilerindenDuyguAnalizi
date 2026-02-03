import cv2

def open_video_safe(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError("Video açılamadı")
    return cap
