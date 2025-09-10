import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical

def load_and_preprocess_data():
    # 1. Load dataset
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()

    # 2. Normalize (0–1)
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # 3. One-hot encode labels
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    print("✅ Data preprocessed successfully")
    print("Training data shape:", x_train.shape)
    print("Test data shape:", x_test.shape)

    return (x_train, y_train), (x_test, y_test)

# للتجربة فقط (مش شرط تسيبيه)
if __name__ == "__main__":
    load_and_preprocess_data()
