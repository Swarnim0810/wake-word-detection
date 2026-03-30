import os
float_size = os.path.getsize("wake_word_model.h5") / 1024
int8_size = os.path.getsize("wake_word_int8.tflite") / 1024
print(f"Float32 model size: {float_size:.1f} KB")
print(f"INT8 model size:    {int8_size:.1f} KB")
print(f"Compression ratio:  {float_size / int8_size:.1f}x")