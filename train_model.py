import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

X = np.load("X.npy")
y = np.load("y.npy")

print("X:", X.shape, "y:", y.shape)

X = X[..., np.newaxis]

indices = np.random.permutation(len(X))
X = X[indices]
y = y[indices]

split = int(0.8 * len(X))
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]

print("Train:", X_train.shape, "Val:", X_val.shape)

model = models.Sequential([
    layers.Conv2D(16, (3, 3), activation='relu', input_shape=(40, 101, 1)),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=32,
    validation_data=(X_val, y_val)
)

model.save("wake_word_model.h5")
print("Model saved!")