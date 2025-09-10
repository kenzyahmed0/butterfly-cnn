import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# ✅ تحميل الموديل
model = load_model("cnn_model.h5")

# ✅ جِب مقاس الصور من الموديل نفسه
input_shape = model.input_shape[1:3]  # (height, width)

st.title("🖼️ CNN Image Classifier")

# ✅ رفع صورة
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # ✅ Resize حسب المقاس اللي الموديل متدرّب عليه
    img = Image.open(uploaded_file).resize(input_shape)
    st.image(img, caption="Uploaded Image", use_column_width=True)

    # ✅ Preprocess
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # ✅ Prediction
    prediction = model.predict(img_array)
    class_idx = np.argmax(prediction) 

    st.success(f"✅ Predicted Class: {class_idx}")