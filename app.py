import streamlit as st
from PIL import Image
import numpy as np
import cv2

st.set_page_config(page_title="CanopyEye")
st.title("🌳 CanopyEye - Urban Tree Mapping")
st.write("YOLO tree-crown detection on aerial imagery | Prototype")

# Sample images jo tumne abhi daali hain
option = st.selectbox("Choose sample image", ["Urban Tree Mapping.png", "Bairan.jpeg"])

img = np.array(Image.open(option))
st.image(img, caption=f"Input: {option}", use_column_width=True)

if st.button("Detect Canopy"):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array([35,40,40]), np.array([85,255,255]))
    cover = (np.count_nonzero(mask) / mask.size) * 100
    st.metric("Estimated Canopy Cover", f"{cover:.2f} %")
    st.image(mask, caption="Detected Canopy Mask (Prototype - HSV)", use_column_width=True)
    st.info("Full YOLOv8 model is under development. This prototype uses HSV-based canopy estimation for demo.")
