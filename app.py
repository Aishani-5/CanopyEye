
#CanopyEye : HSV + YOLO Hybrid
import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="CanopyEye", layout="wide")
st.title("🌳 CanopyEye - Urban Tree Mapping ")
st.write("HSV + YOLO tree-crown detection on aerial imagery  [Prototype]")
# Load YOLO model - pehle train karke best.pt bana lo
@st.cache_resource
def load_model():
    try:
        model = YOLO("best.pt")  # tumhari trained file
        return model
    except:
        return None

model = load_model()

uploaded = st.file_uploader("Upload a Satellite Image ", type=["jpg","png","jpeg"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    img_np = np.array(img)
    st.image(img, caption="Uploaded Image", use_column_width=True)

    mode = st.radio("Choose a Model:", ["HSV Quick Estimate", "YOLO Detection"])

    # ---------- HSV MODE ----------
    if mode == "HSV Quick Estimate":
        hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
        # Green canopy range
        lower = np.array([35, 40, 40])
        upper = np.array([85, 255, 255])
        mask = cv2.inRange(hsv, lower, upper)
        coverage = (np.count_nonzero(mask) / mask.size) * 100

        st.metric("Canopy Coverage (HSV)", f"{coverage:.2f}%")
        st.image(mask, caption="HSV Mask - Green Canopy", clamp=True)

    # ---------- YOLO MODE ----------
    if mode == "YOLO Detection":
        if model is None:
            st.error("best.pt not found!  YOLO untrained - best.pt must be added with the app.")
        else:
            results = model.predict(img_np, conf=0.25)
            # Result wali image
            res_img = results[0].plot()
            st.image(res_img, caption="YOLO Detection", use_column_width=True)

            # Canopy % from YOLO mask
            if results[0].masks is not None:
                masks = results[0].masks.data.cpu().numpy()
                total_mask = np.sum(masks, axis=0) > 0
                yolo_coverage = (np.sum(total_mask) / total_mask.size) * 100
                st.metric("Canopy Coverage (YOLO)", f"{yolo_coverage:.2f}%")
            else:
                st.warning(" Reduce  Confidence ")






