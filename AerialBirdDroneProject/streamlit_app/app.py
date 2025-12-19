import streamlit as st
from ultralytics import YOLO
import cv2
import tempfile
import numpy as np
import os

# ------------------------------------
# Load YOLO Model
# ------------------------------------
model_path = "runs/detect/train3/weights/best.pt"   # Update if folder name changes
model = YOLO(model_path)

st.title("🛩️ Drone vs Bird Detection System")
st.write("Upload an image or use your webcam for real-time detection.")

# ------------------------------------
# IMAGE UPLOAD DETECTION
# ------------------------------------
st.header("📸 Image Upload Detection")

uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    # Save uploaded file with original extension
    suffix = os.path.splitext(uploaded_file.name)[1]
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temp_file.write(uploaded_file.read())

    # YOLO inference
    results = model(temp_file.name)
    annotated_img = results[0].plot()

    st.image(annotated_img, caption="Detection Result", use_container_width=True)


# ------------------------------------
# REAL-TIME WEBCAM DETECTION
# ------------------------------------
st.header("🎥 Real-Time Webcam Detection")

# Start / Stop buttons
start_cam = st.button("Start Webcam", key="start_button")
stop_cam = st.button("Stop Webcam", key="stop_button")

# Persistent state for webcam
if "cam_running" not in st.session_state:
    st.session_state.cam_running = False

if start_cam:
    st.session_state.cam_running = True

if stop_cam:
    st.session_state.cam_running = False

# Placeholder for displaying frames
stframe = st.empty()

if st.session_state.cam_running:
    cap = cv2.VideoCapture(0)

    while st.session_state.cam_running:
        ret, frame = cap.read()
        if not ret:
            st.error("❌ Could not access webcam.")
            break

        # YOLO inference
        results = model.predict(frame, imgsz=480, verbose=False)
        annotated = results[0].plot()

        # Convert BGR → RGB
        annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        # Display frame
        stframe.image(annotated, channels="RGB", use_container_width=True)

        # If stop button pressed, exit loop
        if stop_cam:
            st.session_state.cam_running = False

    cap.release()
