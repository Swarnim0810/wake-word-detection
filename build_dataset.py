import os
import librosa
import numpy as np
from tqdm import tqdm

DATA_PATH = "speech_commands_v0.02"
TARGET_WORD = "yes"
TARGET_FRAMES = 101

def preprocess(file_path):
    y, sr = librosa.load(file_path, sr=16000)

    y = np.append(y[0], y[1:] - 0.97 * y[:-1])

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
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


positive_samples = []
negative_samples = []

all_wav_files = []
for label in os.listdir(DATA_PATH):
    folder = os.path.join(DATA_PATH, label)
    if not os.path.isdir(folder):
        continue
    for file in os.listdir(folder):
        if file.endswith(".wav"):
            all_wav_files.append((label, os.path.join(folder, file)))

print(f"Total files found: {len(all_wav_files)}")

for label, file_path in tqdm(all_wav_files, desc="Processing"):
    try:
        mel = preprocess(file_path)
        if mel.shape != (40, TARGET_FRAMES):
            continue
        if label == TARGET_WORD:
            positive_samples.append((mel, 1))
        else:
            negative_samples.append((mel, 0))
    except:
        continue

print(f"Positives: {len(positive_samples)}, Negatives (raw): {len(negative_samples)}")

max_negatives = 5 * len(positive_samples)
np.random.shuffle(negative_samples)
negative_samples = negative_samples[:max_negatives]

all_samples = positive_samples + negative_samples
np.random.shuffle(all_samples)

X = np.array([s[0] for s in all_samples])
y = np.array([s[1] for s in all_samples])

print("Dataset shape:", X.shape)
print("Labels shape:", y.shape)
print(f"Positive count: {y.sum()}, Negative count: {(y == 0).sum()}")

np.save("X.npy", X)
np.save("y.npy", y)
print("Saved X.npy and y.npy")
