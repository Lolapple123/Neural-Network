import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Load the MNIST dataset
(X_train, y_train), (X_test, y_test) = (
    keras.datasets.mnist.load_data()
)

print("Training images:", X_train.shape)
print("Training labels:", y_train.shape)
print("Test images:", X_test.shape)
print("Test labels:", y_test.shape)

print("Pixel values:", X_train.min(), X_train.max())
print("Example label:", y_train[0])



X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

print("New training pixel range:", X_train.min(), X_train.max())
print("New test pixel range:", X_test.min(), X_test.max())


model = keras.Sequential([
    keras.Input(shape=(28, 28)),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax")
])

model.summary()

#task4

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=128,
    validation_split=0.1
)

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("Test loss:", test_loss)
print("Test accuracy:", test_accuracy)



# Task 6: Experiment 2 - 64 hidden neurons

model_64 = keras.Sequential([
    keras.Input(shape=(28, 28)),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax")
])

model_64.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train the new model
history_64 = model_64.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=128,
    validation_split=0.1
)

# Evaluate the new model
test_loss_64, test_accuracy_64 = model_64.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\n--- Experiment 2: 64 neurons ---")
print("Training accuracy:", history_64.history["accuracy"][-1])
print("Validation accuracy:", history_64.history["val_accuracy"][-1])
print("Test loss:", test_loss_64)
print("Test accuracy:", test_accuracy_64)


# Task 6: Experiment 3 - 256 hidden neurons

model_256 = keras.Sequential([
    keras.Input(shape=(28, 28)),
    layers.Flatten(),
    layers.Dense(256, activation="relu"),
    layers.Dense(10, activation="softmax")
])

model_256.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train the new model
history_256 = model_256.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=128,
    validation_split=0.1
)

# Evaluate the new model
test_loss_256, test_accuracy_256 = model_256.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\n--- Experiment 3: 256 neurons ---")
print("Training accuracy:", history_256.history["accuracy"][-1])
print("Validation accuracy:", history_256.history["val_accuracy"][-1])
print("Test loss:", test_loss_256)
print("Test accuracy:", test_accuracy_256)

# Task 6: Experiment 4 10 epochs

model_256 = keras.Sequential([
    keras.Input(shape=(28, 28)),
    layers.Flatten(),
    layers.Dense(256, activation="relu"),
    layers.Dense(10, activation="softmax")
])

model_256.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train the new model
history_256 = model_256.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=128,
    validation_split=0.1
)

# Evaluate the new model
test_loss_256, test_accuracy_256 = model_256.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\n--- Experiment 4: 10 epochs ---")
print("Training accuracy:", history_256.history["accuracy"][-1])
print("Validation accuracy:", history_256.history["val_accuracy"][-1])
print("Test loss:", test_loss_256)
print("Test accuracy:", test_accuracy_256)

# Task 6: Experiment 3 - 256 hidden neurons

model_256 = keras.Sequential([
    keras.Input(shape=(28, 28)),
    layers.Flatten(),
    layers.Dense(256, activation="relu"),
    layers.Dense(256, activation="relu"),
    layers.Dense(10, activation="softmax")
])

model_256.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train the new model
history_256 = model_256.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=128,
    validation_split=0.1
)

# Evaluate the new model
test_loss_256, test_accuracy_256 = model_256.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\n--- Experiment 5: 2 hidden layers ---")
print("Training accuracy:", history_256.history["accuracy"][-1])
print("Validation accuracy:", history_256.history["val_accuracy"][-1])
print("Test loss:", test_loss_256)
print("Test accuracy:", test_accuracy_256)

