import numpy as np
import tensorflow as tf

X = np.load("X.npy")
X_sample = X[:200].astype(np.float32)
X_sample = X_sample[..., np.newaxis]

model = tf.keras.models.load_model("wake_word_model.h5")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

def representative_dataset():
    for i in range(len(X_sample)):
        yield [X_sample[i:i+1]]

converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite_model = converter.convert()

with open("wake_word_int8.tflite", "wb") as f:
    f.write(tflite_model)

print(f"Float32 model size: {len(tf.io.serialize_keras_model(model).numpy()) / 1024:.1f} KB")
print(f"INT8 model size:    {len(tflite_model) / 1024:.1f} KB")
print("Saved wake_word_int8.tflite")