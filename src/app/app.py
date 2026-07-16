import os
import sys
import streamlit as st
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.utils import load_config
from utils.logger import setup_logger
from explainability.gradcam import generate_gradcam
from detection.inference import predict_yolo
from segmentation.inference import SegmentationPredictor

# Setup App Logger
base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
app_logger = setup_logger('streamlit_app', os.path.join(base_dir, 'logs', 'app.log'))

st.set_page_config(page_title="Brain Tumor AI", layout="wide")

st.title("Brain Tumor Analysis Dashboard")

st.sidebar.title("Configuration")
analysis_type = st.sidebar.selectbox(
    "Select Analysis Task", 
    ["Classification & Explainability", "Tumor Detection (YOLOv8)", "Tumor Segmentation (U-Net)"]
)

uploaded_file = st.sidebar.file_uploader("Upload MRI Image", type=["jpg", "jpeg", "png", "tif"])

if uploaded_file is not None:
    # Save uploaded file to temp
    temp_dir = os.path.join(base_dir, "outputs", "temp")
    os.makedirs(temp_dir, exist_ok=True)
    temp_path = os.path.join(temp_dir, "temp_upload.jpg")
    
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
        
    image = Image.open(temp_path)
    
    if analysis_type == "Classification & Explainability":
        app_logger.info("Running Classification & Explainability")
        st.subheader("Classification & Grad-CAM")
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(image, caption="Uploaded MRI", use_container_width=True)
            
        with st.spinner("Running Classification and Grad-CAM..."):
            try:
                # generate_gradcam returns dict with arrays and predictions
                import matplotlib
                matplotlib.use('Agg') # Ensure non-interactive backend for server
                results = generate_gradcam(temp_path)
                
                if results:
                    with col2:
                        st.success(f"Prediction: **{results['predicted_class']}**")
                        st.info(f"Confidence: **{results['confidence']:.2%}**")
                        
                    st.subheader("Explainability (Grad-CAM)")
                    g_col1, g_col2 = st.columns(2)
                    with g_col1:
                        st.image(results['heatmap'], caption="Heatmap", use_container_width=True)
                    with g_col2:
                        st.image(results['overlay'], caption="Overlay", use_container_width=True)
                else:
                    st.error("Failed to generate Grad-CAM. Check terminal logs.")
                    app_logger.error("Failed to generate Grad-CAM.")
                    
            except Exception as e:
                st.error(f"Error during classification: {e}")
                app_logger.error(f"Error during classification: {e}")
                
    elif analysis_type == "Tumor Detection (YOLOv8)":
        app_logger.info("Running YOLOv8 Detection")
        st.subheader("YOLOv8 Tumor Detection")
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(image, caption="Uploaded MRI", use_container_width=True)
            
        with st.spinner("Running YOLOv8 Detection..."):
            try:
                detections, annotated_img = predict_yolo(temp_path, save_visualization=False)
                
                with col2:
                    if len(detections) == 0:
                        st.success("No tumors detected.")
                    else:
                        st.warning(f"Detected {len(detections)} tumor(s)!")
                        for i, det in enumerate(detections):
                            st.write(f"**Tumor {i+1}:** {det['class_name']} (Conf: {det['confidence']:.2f})")
                
                st.subheader("Detection Result")
                st.image(annotated_img, caption="YOLOv8 Bounding Boxes", use_container_width=True)
                
            except Exception as e:
                st.error(f"Error during detection: {e}")
                app_logger.error(f"Error during detection: {e}")
                
    elif analysis_type == "Tumor Segmentation (U-Net)":
        app_logger.info("Running U-Net Segmentation")
        st.subheader("U-Net Tumor Segmentation")
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(image, caption="Uploaded MRI", use_container_width=True)
            
        with st.spinner("Running U-Net Segmentation..."):
            try:
                import cv2
                import numpy as np
                predictor = SegmentationPredictor()
                binary_mask, prob_map = predictor.predict(temp_path)
                
                # Calculate Tumor Area Percentage
                total_pixels = binary_mask.size
                tumor_pixels = np.sum(binary_mask)
                tumor_area_pct = (tumor_pixels / total_pixels) * 100
                
                with col2:
                    st.info(f"Estimated Tumor Area: **{tumor_area_pct:.2f}%** of image")
                    if tumor_pixels > 0:
                        st.warning("Tumor tissue detected.")
                    else:
                        st.success("No tumor tissue detected.")
                
                st.subheader("Segmentation Results")
                r_col1, r_col2, r_col3 = st.columns(3)
                
                with r_col1:
                    # Colormap for probability map
                    prob_colored = cv2.applyColorMap((prob_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
                    prob_rgb = cv2.cvtColor(prob_colored, cv2.COLOR_BGR2RGB)
                    st.image(prob_rgb, caption="Probability Heatmap", use_container_width=True)
                    
                with r_col2:
                    mask_display = (binary_mask * 255).astype(np.uint8)
                    st.image(mask_display, caption="Binary Mask", use_container_width=True)
                    
                with r_col3:
                    orig_img = cv2.imread(temp_path, cv2.IMREAD_COLOR)
                    orig_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
                    overlay = orig_rgb.copy()
                    overlay[binary_mask == 1] = [255, 0, 0]
                    overlay_blended = cv2.addWeighted(overlay, 0.5, orig_rgb, 0.5, 0)
                    st.image(overlay_blended, caption="Overlay", use_container_width=True)
                    
            except Exception as e:
                st.error(f"Error during segmentation: {e}")
                app_logger.error(f"Error during segmentation: {e}")
