import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

# CONFIG
IMG_SIZE = 224
MODEL_PATH = "model/defect_model.h5"
CLASSES_PATH = "model/classes.npy"

# LOAD MODEL
model = load_model(MODEL_PATH)
classes = np.load(CLASSES_PATH)

st.set_page_config(page_title="Defect Detection", layout="centered")
st.title("Defect Detection in Manufacturing")
st.write("Upload a surface image to detect defect type")

# IMAGE UPLOAD
uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB") 
    st.image(image, caption="Uploaded Image", width=400)
    image = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0) 

    # Predict
    prediction = model.predict(img_array)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    st.success(f"Predicted Defect: **{classes[class_index]}**")
    st.info(f"📊 Confidence: **{confidence:.2f}%**")
