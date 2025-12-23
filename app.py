import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# ==============================
# KONFIGURASI HALAMAN
# ==============================
st.set_page_config(
    page_title="Cat Breed Classification",
    layout="centered"
)

st.title("🐱 Cat Breed Classification")
st.write(
    "Aplikasi ini mengklasifikasikan **ras kucing** menggunakan "
    "model *Deep Learning* berbasis CNN dan Transfer Learning."
)

# ==============================
# LOAD CLASS NAMES
# ==============================
CLASS_DIR = "dataset/train"
CLASS_NAMES = sorted(os.listdir(CLASS_DIR))
NUM_CLASSES = len(CLASS_NAMES)

# ==============================
# LOAD MODEL
# ==============================
@st.cache_resource
def load_model(model_name):
    if model_name == "CNN Non-Pretrained":
        return tf.keras.models.load_model("cnn_non_pretrained.h5")
    elif model_name == "MobileNetV2":
        return tf.keras.models.load_model("mobilenetv2_transfer_learning.h5")
    elif model_name == "ResNet50":
        return tf.keras.models.load_model("resnet50_transfer_learning.h5")

# ==============================
# PILIH MODEL
# ==============================
st.subheader("🔍 Pilih Model")
model_choice = st.selectbox(
    "Pilih model yang akan digunakan:",
    ["CNN Non-Pretrained", "MobileNetV2", "ResNet50"]
)

model = load_model(model_choice)

# ==============================
# UPLOAD GAMBAR
# ==============================
st.subheader("📤 Upload Gambar Kucing")
uploaded_file = st.file_uploader(
    "Upload gambar (jpg / png)",
    type=["jpg", "jpeg", "png"]
)

# ==============================
# PREPROCESS IMAGE
# ==============================
def preprocess_image(image):
    image = image.resize((224, 224))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# ==============================
# PREDIKSI
# ==============================
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Gambar yang diunggah", use_container_width=True)

    img_array = preprocess_image(image)

    if st.button("🔮 Prediksi"):
        predictions = model.predict(img_array)
        predicted_index = np.argmax(predictions)
        confidence = predictions[0][predicted_index] * 100

        st.success(f"🐾 **Prediksi Ras Kucing:** {CLASS_NAMES[predicted_index]}")
        st.info(f"📊 **Confidence:** {confidence:.2f}%")

        # Tampilkan probabilitas semua kelas
        st.subheader("📈 Probabilitas Semua Kelas")
        prob_dict = {
            CLASS_NAMES[i]: float(predictions[0][i])
            for i in range(NUM_CLASSES)
        }
        st.bar_chart(prob_dict)

# ==============================
# FOOTER
# ==============================
st.markdown("---")
st.caption(
    "Sistem ini dijalankan secara lokal menggunakan Streamlit "
    "dan digunakan untuk demonstrasi model pembelajaran mesin."
)
