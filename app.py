import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="CanopyEye", layout="wide")

st.markdown("""
<style>
.stApp {
    background-color: #F1F8E9 !important;
}
h1, h2, h3, p, label, span, div {
    color: #212121 !important;
}
h1 {
    color: #1B5E20 !important;
    text-align: center !important;
    font-size: 42px !important;
}
.card {
    background-color: #FFFFFF !important;
    padding: 20px !important;
    border-radius: 16px !important;
    border: 1px solid #C8E6C9 !important;
    box-shadow: 0 4px 12px rgba(0,0,0,0.08) !important;
}
[data-testid="stFileUploader"] {
    background-color: #FFFFFF !important;
    border-radius: 12px !important;
    border: 1px solid #C8E6C9 !important;
    padding: 12px !important;
}
[data-testid="stFileUploader"] * {
    color: #212121 !important;
    background-color: #FFFFFF !important;
}
[data-testid="stFileUploader"] button {
    background-color: #2E7D32 !important;
    color: white !important;
    border: none !important;
}
[data-testid="stFileUploader"] section {
    background-color: #FFFFFF !important;
    border: 1px dashed #2E7D32 !important;
}
[data-testid="stAlert"] {
    background-color: #FFFFFF !important;
    color: #212121 !important;
    border: 1px solid #C8E6C9 !important;
    border-radius: 12px !important;
}
[data-testid="stAlert"] * {
    color: #212121 !important;
    background-color: transparent !important;
}
.stRadio > div {
    background-color: #FFFFFF !important;
    padding: 12px !important;
    border-radius: 12px !important;
    border: 1px solid #C8E6C9 !important;
}
[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    padding: 16px !important;
    border-radius: 12px !important;
    border: 1px solid #C8E6C9 !important;
}
[data-testid="stMetricValue"] {
    color: #2E7D32 !important;
}
.result-box {
    background-color: #E8F5E9 !important;
    padding: 16px !important;
    border-radius: 12px !important;
    border: 1px solid #A5D6A7 !important;
}
.result-box p, .result-box h3 {
    color: #1B5E20 !important;
}
</style>
""", unsafe_allow_html=True)
st.markdown("<h1>🌿 CanopyEye 🌿</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; font-size:18px; color:#33691E;'>HSV + YOLO Canopy Estimator</p>", unsafe_allow_html=True)
st.markdown("---")

@st.cache_resource
def load_model():
    try:
        model = YOLO("yolov8n-seg.pt")
        # Redefine labels 
        for idx in list(model.names.keys()):
            model.names[idx] = "Tree Canopy"
        return model
    except:
        return None

model = load_model()

# uploadss
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Upload Satellite Image")
uploaded = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg"], label_visibility="collapsed")
st.markdown('</div>', unsafe_allow_html=True)

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    img_np = np.array(img)
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.image(img, caption="Uploaded Image", use_column_width=True)
        mode = st.radio("Select Mode:", ["HSV Quick Estimate", "YOLO Detection"])
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="result-box">', unsafe_allow_html=True)
        st.subheader("Analysis Result")

        # HSV MODE - Quick green canopy estimation
        if mode == "HSV Quick Estimate":
            hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
            lower = np.array([35, 40, 40])
            upper = np.array([85, 255, 255])
            mask = cv2.inRange(hsv, lower, upper)
            coverage = (np.count_nonzero(mask) / mask.size) * 100
            st.metric("Canopy Coverage (HSV)", f"{coverage:.2f}%")
            st.image(mask, caption="HSV Mask - Green Canopy", clamp=True)

        # YOLO MODE - Segmentation only, labels hidden to avoid wrong COCO labels
        if mode == "YOLO Detection":
            if model is None:
                st.error("Model failed to load.")
            else:
                results = model.predict(img_np, conf=0.25, verbose=False)
                if results[0].masks is not None:
                    masks = results[0].masks.data.cpu().numpy()
                    combined = np.sum(masks, axis=0) > 0
                    combined_resized = cv2.resize(combined.astype(np.uint8), (img_np.shape[1], img_np.shape[0]))
                    overlay = img_np.copy()
                    overlay[combined_resized > 0] = [0, 200, 0]
                    blended = cv2.addWeighted(img_np, 0.7, overlay, 0.3, 0)
                    st.image(blended, caption="YOLO Segmentation - Tree Canopy", use_column_width=True)
                    yolo_coverage = (np.sum(combined_resized > 0) / combined_resized.size) * 100
                    st.metric("Canopy Coverage (YOLO)", f"{yolo_coverage:.2f}%")
                    st.success("Detection Complete - Tree Canopy")
                else:
                    st.warning("No canopy segment detected. Try HSV mode.")
        st.markdown('</div>', unsafe_allow_html=True)
else:
    st.info("Upload a satellite image above to start.")




