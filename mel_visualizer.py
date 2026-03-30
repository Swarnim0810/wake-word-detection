import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# Load audio
audio_path = "test.wav"  
y, sr = librosa.load(audio_path, sr=16000)

print("Audio shape:", y.shape)
print("Sample rate:", sr)

# Pre-emphasis
pre_emphasis = 0.97
y = np.append(y[0], y[1:] - pre_emphasis * y[:-1])

# Mel spectrogram
mel_spec = librosa.feature.melspectrogram(
    y=y,
    sr=sr,
    n_fft=512,
    hop_length=160,
    win_length=400,
    n_mels=40
)

mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

plt.figure(figsize=(10, 4))
librosa.display.specshow(mel_spec_db, sr=sr, hop_length=160, x_axis='time', y_axis='mel')
plt.colorbar(format='%+2.0f dB')
plt.title("Mel Spectrogram")
plt.tight_layout()
plt.show()