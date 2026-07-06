import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# konfigurasi MediaPipe Task API
model_path = 'hand_landmarker.task'
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7
)

# buat objek landmarker
landmarker = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

while True:
    ret,frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape
    
    # -----------------------------------------
    # EFEK WARNA RISOGRAPH( UNTUK SELURUH LAYAR)
    # ------------------------------------------
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # efek blur
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # naikkan kontras (tresholding)
    _, thresh = cv2.threshold(gray_blur, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    
    # kanvas kosong untuk tinta Risography neon
    efek_riso = np.zeros_like(frame)
    
    #warnai area yang lolos threshold dengan warna neon pilihanmu BGR (B,G,R)
    # ini warna KUNING TERANG
    efek_riso[thresh == 255] = [0, 255, 255]
    efek_riso[thresh == 0] = [100, 0, 0] # area gelap warna BIRU TUA pekat
    
    # -----------------------------------------
    # DETEKSI JARI PAKAI TASK API
    # ------------------------------------------
    
    # MEDIAPIPE MEMBUTUHKAN OBJEK mp.Image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    # deteksi koordinat tangan 
    detection_result = landmarker.detect(mp_image)
    
    # kanvas hitam mask kosong
    mask = np.zeros((h, w), dtype=np.uint8)
    
    # mediapipe mendeteksi adanya tangan di kamera
    if detection_result.hand_landmarks:
        # ambil koordinat tangan pertama yg terdeteksi
        hand_landmarks = detection_result.hand_landmarks[0]
        
        #Jempol (4)
        pt1 = [int(hand_landmarks[4].x * w), int(hand_landmarks[4].y * h)]
            
        #Telunjuk (8)
        pt2 = [int(hand_landmarks[8].x * w), int(hand_landmarks[8].y * h)]
            
        #Kelingking (20)
        pt3 = [int(hand_landmarks[20].x * w), int(hand_landmarks[20].y * h)]
            
        # masukkan 3 koordinat jari kebentuk segitiga tetap
        titik_segitiga = np.array([pt1, pt2, pt3], np.int32)
            
        # gambar segitiga putih diatas kanvas topeng hitam
        cv2.fillPoly(mask, [titik_segitiga], 255)
    
    # -----------------------------------------
    # COMPOSITING / PENGGABUNGAN
    # ------------------------------------------
    # mengambil efek riso untuk dalam segitiga
    segitiga_berwarna = cv2.bitwise_and(efek_riso, efek_riso, mask=mask)
    
    # ambil gambar asli hanya untuk diluar segitiga (mask dibalik menggunakan bitwise_not)
    mask_luar = cv2.bitwise_not(mask)
    background_asli = cv2.bitwise_and(frame, frame, mask=mask_luar)
    
    # gabungin dua-duanya jadi satu frame (background_asli, segitiga_berwarna)
    hasil_akhir = cv2.add(background_asli, segitiga_berwarna)
    
    # -----------------------------------------
    # LIHAT HASIL
    # ------------------------------------------
    cv2.imshow('Proyek Risography segitiga', hasil_akhir)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    
cap.release()
cv2.destroyAllWindows()

