import numpy as np
import sounddevice as sd
import librosa
import tensorflow as tf
import cv2
import threading
import time

# ---- Parameters ----
SAMPLE_RATE = 16000
DURATION = 1.0
TARGET_FRAMES = 101
GRACE_PERIOD = 3.0  # seconds to keep listening after person leaves

# ---- Load model ----
model = tf.keras.models.load_model("wake_word_model.h5")

# ---- Presence state ----
person_present = False
last_seen_time = 0
presence_lock = threading.Lock()

# ---- HOG Person Detector ----
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

def presence_detection_thread():
    global person_present, last_seen_time

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam")
        return

    print("Webcam started — scanning for presence...")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        # Resize for speed
        small = cv2.resize(frame, (320, 240))

        boxes, _ = hog.detectMultiScale(
            small,
            winStride=(8, 8),
            padding=(4, 4),
            scale=1.05
        )

        with presence_lock:
            if len(boxes) > 0:
                person_present = True
                last_seen_time = time.time()
            else:
                if time.time() - last_seen_time > GRACE_PERIOD:
                    person_present = False

        # Draw boxes and status on frame
        for (x, y, w, h) in boxes:
            cv2.rectangle(frame, (x*2, y*2), ((x+w)*2, (y+h)*2), (0, 255, 0), 2)

        with presence_lock:
            status = "PRESENT" if person_present else "ABSENT"
        color = (0, 255, 0) if status == "PRESENT" else (0, 0, 255)
        cv2.putText(frame, f"Person: {status}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        cv2.imshow("Presence Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ---- Preprocess audio ----
def preprocess(audio):
    audio = np.append(audio[0], audio[1:] - 0.97 * audio[:-1])

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=512,
        hop_length=160,
        win_length=400,
        n_mels=40
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)

    if mel_db.shape[1] > TARGET_FRAMES:
        start = (mel_db.shape[1] - TARGET_FRAMES) // 2
        mel_db = mel_db[:, start:start + TARGET_FRAMES]
    else:
        pad_width = TARGET_FRAMES - mel_db.shape[1]
        mel_db = np.pad(mel_db, ((0, 0), (0, pad_width)))

    mel_db = (mel_db + 80) / 80

    return mel_db

# ---- Start presence thread ----
t = threading.Thread(target=presence_detection_thread, daemon=True)
t.start()

# Give webcam a moment to initialize
time.sleep(2)

print("System ready. Waiting for presence...")

# ---- Main inference loop ----
while True:
    with presence_lock:
        active = person_present

    if not active:
        print("No person detected — sleeping...")
        time.sleep(0.5)
        continue

    # Person present — run audio inference
    audio = sd.rec(int(SAMPLE_RATE * DURATION),
                   samplerate=SAMPLE_RATE,
                   channels=1,
                   dtype='float32')
    sd.wait()
    audio = audio.flatten()

    mel = preprocess(audio)
    mel = np.expand_dims(mel, axis=(0, -1))  # (1, 40, 101, 1)

    pred = model.predict(mel, verbose=0)[0][0]
    print(f"[ACTIVE] Confidence: {pred:.2f}")

    if pred > 0.5:
        print("Wake word detected!")


