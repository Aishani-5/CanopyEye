import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="🌿CanopyEye", layout="wide")

st.markdown("""
<style>
.stApp {
    background-color: #F1F8E9;
}
h1 {
    color: #1B5E20 !important;
    text-align: center;
    font-size: 42px !important;
}
h2, h3, p, label {
    color: #212121 !important;
}
/* Card style for uploader and result */
.card {
    background-color: white;
    padding: 20px;
    border-radius: 16px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    border: 1px solid #C8E6C9;
    margin-bottom: 16px;
}
/* Green button */
.stButton>button {
    background-color: #2E7D32 !important;
    color: white !important;
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: bold;
    border: none;
    width: 100%;
}
/* Radio box */
.stRadio > div {
    background-color: #FFFFFF;
    padding: 12px;
    border-radius: 12px;
    border: 1px solid #C8E6C9;
}
/* Metric */
[data-testid="stMetricValue"] {
    color: #2E7D32 !important;
    font-size: 32px !important;
}
[data-testid="stMetric"] {
    background-color: white;
    padding: 16px;
    border-radius: 12px;
    border: 1px solid #C8E6C9;
}
</style>
""", unsafe_allow_html=True)

st.title("CanopyEye")
st.markdown("<p style='text-align:center; font-size:18px; color:#33691E;'>HSV + YOLO Canopy Estimator</p>", unsafe_allow_html=True)
st.markdown("---")


@st.cache_resource
def load_model():
    try:
        # Pretrained YOLOv8 segmentation model
        model = YOLO("yolov8n-seg.pt")
        # Redefine all labels to Tree Canopy
        # COCO dataset has no tree class, so we map all classes to canopy
        for idx in list(model.names.keys()):
            model.names[idx] = "Tree Canopy"
        return model
    except:
        return None

model = load_model()

with st.container():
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
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Analysis Result")

        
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

       
        # YOLO is used for segmentation with redefined labels
        if mode == "YOLO Detection":
            if model is None:
                st.error("Model failed to load. Check ultralytics in requirements.txt.")
            else:
                results = model.predict(img_np, conf=0.25, verbose=False)
                res_img = results[0].plot()
                st.image(res_img, caption="YOLO Detection - Tree Canopy", use_column_width=True)
                st.success("Detection Complete - Labels redefined to Tree Canopy")
                if results[0].masks is not None:
                    masks = results[0].masks.data.cpu().numpy()
                    combined = np.sum(masks, axis=0) > 0
                    yolo_coverage = (np.sum(combined) / combined.size) * 100
                    st.metric("Canopy Coverage (YOLO)", f"{yolo_coverage:.2f}%")
        st.markdown('</div>', unsafe_allow_html=True)
else:
    st.info("Upload a satellite image above to start.")





