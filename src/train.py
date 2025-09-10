import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from preprocessing import load_and_preprocess_data

# -----------------------
# 1. Load preprocessed data
# -----------------------
(x_train, y_train), (x_test, y_test) = load_and_preprocess_data()

# -----------------------
# 2. Build CNN Model
# -----------------------
model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(32,32,3)),
    MaxPooling2D((2,2)),

    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D((2,2)),

    Conv2D(128, (3,3), activation="relu"),
    MaxPooling2D((2,2)),

    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(10, activation="softmax")   # 10 classes
])

# -----------------------
# 3. Compile Model
# -----------------------
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# -----------------------
# 4. Train Model
# -----------------------
history = model.fit(
    x_train, y_train,
    epochs=10,
    batch_size=64,
    validation_data=(x_test, y_test)
)

# -----------------------
# 5. Evaluate Model
# -----------------------
loss, acc = model.evaluate(x_test, y_test, verbose=0)
print(f"🎯 Test Accuracy: {acc:.4f}")

# بعد التدريب
model.save("cnn_model.h5")
print("✅ Model saved successfully as cnn_model.h5")
