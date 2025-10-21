import numpy as np
import pandas as pd
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Conv2DTranspose, Input, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import accuracy_score

# # Noise functions
def add_gaussian_noise(x, std=0.1):
    return np.clip(x + np.random.normal(0, std, x.shape), 0, 1)

def add_salt_pepper(x, amount=0.02):
    noisy = x.copy()
    num = int(amount * x.shape[1] * x.shape[2])
    for i in range(x.shape[0]):
        coords = (np.random.randint(0, x.shape[1], num), np.random.randint(0, x.shape[2], num))
        noisy[i][coords[0], coords[1], :] = 1
        coords = (np.random.randint(0, x.shape[1], num), np.random.randint(0, x.shape[2], num))
        noisy[i][coords[0], coords[1], :] = 0
    return noisy

def add_speckle_noise(x, std=0.1):
    return np.clip(x + x * np.random.normal(0, std, x.shape), 0, 1)

def add_poisson_noise(x):
    return np.clip(np.random.poisson(x * 255) / 255, 0, 1)

# Load data
(x_train, y_train), (x_test, y_test) = cifar10.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0
y_train, y_test = y_train.flatten(), y_test.flatten()

# Autoencoder
autoencoder = Sequential([
    # --- Encoder ---
    Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(32, 32, 3)),
    MaxPooling2D((2, 2), padding='same'),
    Conv2D(64, (3, 3), activation='relu', padding='same'),
    MaxPooling2D((2, 2), padding='same'),

    # --- Decoder ---
    Conv2DTranspose(64, (3, 3), strides=2, activation='relu', padding='same'),
    Conv2DTranspose(32, (3, 3), strides=2, activation='relu', padding='same'),
    Conv2D(3, (3, 3), activation='sigmoid', padding='same')
])

autoencoder.compile(optimizer=Adam(), loss='mse')

x_train_noisy = add_gaussian_noise(x_train, 0.1)
autoencoder.fit(x_train_noisy, x_train, epochs=15, batch_size=128, validation_split=0.1, verbose=2)

# CNN
cnn = Sequential([
    Conv2D(32, (3,3), activation='relu', padding='same', input_shape=(32,32,3)),
    MaxPooling2D((2,2)),
    Conv2D(64, (3,3), activation='relu', padding='same'),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(10, activation='softmax')
])
cnn.compile(optimizer=Adam(), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
cnn.fit(x_train, y_train, epochs=15, batch_size=128, validation_split=0.1, verbose=2)

# Testing model
noises = {
    "gaussian_0.1": add_gaussian_noise(x_test, 0.1),
    "gaussian_0.2": add_gaussian_noise(x_test, 0.2),
    "saltpepper_0.02": add_salt_pepper(x_test, 0.02),
    "speckle_0.1": add_speckle_noise(x_test, 0.1),
    "poisson": add_poisson_noise(x_test)
}

results = []
for name, noisy in noises.items():
    denoised = autoencoder.predict(noisy)
    preds = np.argmax(cnn.predict(denoised), axis=1)
    acc = accuracy_score(y_test, preds)
    results.append({"experiment": "AE + CNN", "noise_type": name, "accuracy": acc})
    print(f"{name}: accuracy after AE = {acc:.4f}")

pd.DataFrame(results).to_csv("results/autoencoder_cnn.csv", index=False)
