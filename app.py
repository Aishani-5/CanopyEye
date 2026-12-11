import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="CanopyEye", layout="wide")


st.markdown("""
<style>
.stApp {
    background-color: #F1F8E9;
}
h1 {
    color: #1B5E20 !important;
    text-align: center;
}
h2, h3, p, label {
    color: #212121 !important;
}
.stButton>button, .stDownloadButton>button {
    background-color: #2E7D32 !important;
    color: white !important;
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: bold;
    border: none;
}
.stRadio > div {
    background-color: #FFFFFF;
    padding: 10px;
    border-radius: 10px;
    border: 1px solid #C8E6C9;
}
[data-testid="stMetricValue"] {
    color: #2E7D32 !important;
}
</style>
""", unsafe_allow_html=True)

st.title("CanopyEye")
st.markdown("<p style='text-align:center; font-size:18px;'>HSV + YOLO Canopy Estimator</p>", unsafe_allow_html=True)
st.markdown("---")

@st.cache_resource
def load_model():
    try:
        # Pretrained YOLOv8 segmentation model
        # No custom dataset or training required for demo
        model = YOLO("yolov8n-seg.pt")
        return model
    except:
        return None

model = load_model()

uploaded = st.file_uploader("Upload Satellite Image", type=["jpg", "png", "jpeg"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    img_np = np.array(img)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(img, caption="Uploaded Image", use_column_width=True)
        mode = st.radio("Select Mode:", ["HSV Quick Estimate", "YOLO Detection"])

    with col2:
        st.subheader("Result")

        # HSV is used for quick green canopy estimation
        if mode == "HSV Quick Estimate":
            hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
            # Green color range for canopy
            lower = np.array([35, 40, 40])
            upper = np.array([85, 255, 255])
            mask = cv2.inRange(hsv, lower, upper)
            coverage = (np.count_nonzero(mask) / mask.size) * 100

            st.metric("Canopy Coverage (HSV)", f"{coverage:.2f}%")
            st.image(mask, caption="HSV Mask - Green Canopy", clamp=True)

        # YOLO is used for object detection and segmentation
        if mode == "YOLO Detection":
            if model is None:
                st.error("Model failed to load. Check ultralytics in requirements.txt.")
            else:
                results = model.predict(img_np, conf=0.25)
                res_img = results[0].plot()
                st.image(res_img, caption="YOLO Detection", use_column_width=True)
                st.success("YOLO Detection Complete!")
else:
    st.info("Upload a satellite image above to start.")





