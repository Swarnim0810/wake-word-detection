import numpy as np
import tensorflow as tf
import time

# Load test data
X = np.load("X.npy")
y = np.load("y.npy")
X = X[..., np.newaxis].astype(np.float32)

# Take a small test set
X_test = X[:500]
y_test = y[:500]

# ---- H5 model inference ----
model = tf.keras.models.load_model("wake_word_model.h5")

start = time.time()
preds_h5 = model.predict(X_test, verbose=0)
h5_time = time.time() - start

preds_h5_binary = (preds_h5.flatten() > 0.5).astype(int)
h5_acc = np.mean(preds_h5_binary == y_test)

# ---- TFLite model inference ----
interpreter = tf.lite.Interpreter(model_path="wake_word_int8.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_scale, input_zero_point = input_details[0]['quantization']
output_scale, output_zero_point = output_details[0]['quantization']

preds_tflite = []
start = time.time()
for i in range(len(X_test)):
    sample = X_test[i:i+1]
    sample_int8 = (sample / input_scale + input_zero_point).astype(np.int8)
    interpreter.set_tensor(input_details[0]['index'], sample_int8)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])
    prob = (output.astype(np.float32) - output_zero_point) * output_scale
    preds_tflite.append(prob[0][0])
tflite_time = time.time() - start

preds_tflite_binary = (np.array(preds_tflite) > 0.5).astype(int)
tflite_acc = np.mean(preds_tflite_binary == y_test)

# ---- Report ----
print(f"H5     accuracy: {h5_acc*100:.2f}%  | inference time: {h5_time:.2f}s")
print(f"TFLite accuracy: {tflite_acc*100:.2f}%  | inference time: {tflite_time:.2f}s")
print(f"Accuracy drop:   {(h5_acc - tflite_acc)*100:.2f}%")
print(f"Speedup:         {h5_time/tflite_time:.2f}x")