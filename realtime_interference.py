import numpy as np
import sounddevice as sd
import librosa
import tensorflow as tf

SAMPLE_RATE = 16000
DURATION = 1.0
TARGET_FRAMES = 101

model = tf.keras.models.load_model("wake_word_model.h5")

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

print("Listening... say 'yes'")

while True:
    audio = sd.rec(int(SAMPLE_RATE * DURATION),
                   samplerate=SAMPLE_RATE,
                   channels=1,
                   dtype='float32')
    sd.wait()
    audio = audio.flatten()

    mel = preprocess(audio)
    mel = np.expand_dims(mel, axis=(0, -1))  # (1, 40, 101, 1)

    pred = model.predict(mel, verbose=0)[0][0]
    print(f"Confidence: {pred:.2f}")

    if pred > 0.5:
        print("Wake word detected!")