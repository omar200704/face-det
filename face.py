import streamlit as st
from ultralytics import YOLO
from PIL import Image

st.title("Face Mask Detection")

model = YOLO("best.pt")

file = st.file_uploader("Upload Image")

if file:
    img = Image.open(file)

    results = model(img)

    st.image(results[0].plot(), channels="BGR")