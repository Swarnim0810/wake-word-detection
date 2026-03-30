# Presence-Aware TinyML Wake Word Detection System

A context-aware, low-power wake word detection system that activates the ML inference pipeline only when a person is detected — simulating a three-state power profile targeting STM32F4 deployment.

## Demo
[Watch Demo Video](assets/demo.mp4)

![Mel Spectrogram](assets/mel_spectrogram_of_test_file.jpeg)

## Pipeline
```
Audio → Pre-emphasis → Hann Window (25ms, 10ms hop) → FFT → 40-band Mel Filterbank → 2D CNN → Detection
```

## Results

| Metric | Value |
|--------|-------|
| Validation Accuracy | 98.9% |
| Real-time Confidence | 0.95+ |
| TFLite Model Size | 380 KB |
| Inference Speedup (int8 vs float32) | 7.18× |
| Accuracy drop after quantization | 0% |

### Model Size Compression
![Model Size](assets/checking_size_of_model.jpeg)

### Quantization Validation
![Quantization Validation](assets/validating_quantization.jpeg)

## How It Works

1. Webcam continuously runs HOG-based person detection
2. When no person is present — system sleeps, no audio processing
3. When person detected — microphone activates, audio captured and preprocessed
4. Wake word ("yes") classified by quantized CNN in real time

## File Structure

| File | Description |
|------|-------------|
| `mel_visualizer.py` | Mel spectrogram visualizer |
| `build_dataset.py` | Dataset builder from Google Speech Commands v2 |
| `train_model.py` | CNN training |
| `realtime_inference.py` | Real-time inference on laptop mic |
| `quantize_model.py` | TFLite int8 quantization |
| `prototype.py` | Full integrated prototype with presence detection |
| `validate_quantization.py` | H5 vs TFLite accuracy and speed comparison |
| `check_size.py` | Model size comparison |
| `wake_word_int8.tflite` | Quantized int8 model |
| `wake_word_model.h5` | Float32 Keras model |

## Setup
```bash
python -m venv venv
venv\Scripts\Activate.ps1
pip install tensorflow librosa sounddevice opencv-python numpy tqdm
```

## Run
```bash
# Full prototype with presence detection
python prototype.py

# Real-time inference only
python realtime_inference.py
```

## Dataset

Google Speech Commands v2 — 105,835 audio files, 1 second clips at 16kHz.
Not included in repo due to size. Download from:
https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz

## Target Hardware

STM32F4 (STM32F411CEU6 Minimum System Board Microcomputer) — board arriving soon. Planned next steps:
- C reimplementation of feature extraction pipeline using CMSIS-DSP
- Tensor arena memory profiling for 32 KB SRAM constraint validation
- Hann window and 40-band Mel filterbank in fixed-point arithmetic