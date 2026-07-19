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
from report_generator import generate_comprehensive_report
from datetime import date

# Setup App Logger
base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
app_logger = setup_logger('streamlit_app', os.path.join(base_dir, 'logs', 'app.log'))

st.set_page_config(page_title="Brain Tumor AI", layout="wide")

# Custom CSS Styling
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    h1, h2, h3 {
        color: #1e3c64;
    }
    .stButton>button {
        background-color: #1e3c64;
        color: white;
        border-radius: 5px;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #2a5288;
        color: white;
    }
    .stDownloadButton>button {
        background-color: #28a745;
        color: white;
        border-radius: 5px;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    .stDownloadButton>button:hover {
        background-color: #218838;
        color: white;
    }
    div[data-testid="stSidebar"] {
        background-color: #e9ecef;
    }
    .css-1d391kg {
        background-color: white;
        padding: 2rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)

st.title("Brain Tumor Analysis Dashboard")

st.sidebar.title("Configuration")
analysis_type = st.sidebar.selectbox(
    "Select Analysis Task", 
    [
        "Comprehensive Analysis & Report",
        "Classification & Explainability", 
        "Tumor Detection (YOLOv8)", 
        "Tumor Segmentation (U-Net)"
    ]
)

uploaded_file = st.sidebar.file_uploader("Upload MRI Image", type=["jpg", "jpeg", "png", "tif"])

if uploaded_file is not None:
    # Save uploaded file to temp as a standardized RGB JPEG
    temp_dir = os.path.join(base_dir, "outputs", "temp")
    os.makedirs(temp_dir, exist_ok=True)
    temp_path = os.path.join(temp_dir, "temp_upload.jpg")
    
    # Convert to RGB to safely handle PNGs with alpha channels or transparent backgrounds
    image = Image.open(uploaded_file).convert("RGB")
    image.save(temp_path, format="JPEG")
    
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
                    
                    # Align exact dimensions if necessary (matching unified_pipeline)
                    if binary_mask.shape != orig_rgb.shape[:2]:
                        binary_mask = cv2.resize(binary_mask, (orig_rgb.shape[1], orig_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
                        
                    overlay = orig_rgb.copy()
                    overlay[binary_mask == 1] = [255, 0, 0]
                    overlay_blended = cv2.addWeighted(overlay, 0.5, orig_rgb, 0.5, 0)
                    st.image(overlay_blended, caption="Overlay", use_container_width=True)
                    
            except Exception as e:
                st.error(f"Error during segmentation: {e}")
                app_logger.error(f"Error during segmentation: {e}")

    elif analysis_type == "Comprehensive Analysis & Report":
        app_logger.info("Running Comprehensive Analysis")
        st.subheader("Comprehensive Medical Analysis & Report Generation")
        
        # Patient Metadata Inputs
        st.markdown("### Patient Information")
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            patient_name = st.text_input("Patient Name", value="John Doe")
        with col_p2:
            report_date = st.date_input("Report Date", value=date.today())
            
        if st.button("Run Comprehensive Analysis"):
            with st.spinner("Analyzing Image... This might take a moment."):
                import matplotlib
                import cv2
                import numpy as np
                matplotlib.use('Agg')
                
                # Run Classification
                class_results = generate_gradcam(temp_path)
                
                # Run Detection
                detections, annotated_img = predict_yolo(temp_path, save_visualization=False)
                
                if class_results:
                    st.markdown("---")
                    st.markdown("### Analysis Results")
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("#### Tumor Classification")
                        st.success(f"**Prediction:** {class_results['predicted_class']} ({class_results['confidence']:.2%} Confidence)")
                        st.image(class_results['overlay'], caption="Grad-CAM Explainability", use_container_width=True)
                        
                        # Save Grad-CAM temporarily for PDF
                        gradcam_temp = os.path.join(temp_dir, "temp_gradcam.jpg")
                        overlay_uint8 = (class_results['overlay'] * 255).astype(np.uint8)
                        cv2.imwrite(gradcam_temp, cv2.cvtColor(overlay_uint8, cv2.COLOR_RGB2BGR))
                        
                    with col2:
                        st.markdown("#### Tumor Detection")
                        if len(detections) > 0:
                            st.warning(f"**{len(detections)} Tumor(s) Detected:** " + ", ".join([d['class_name'] for d in detections]))
                        else:
                            st.success("**No Tumors Detected**")
                        st.image(annotated_img, caption="YOLOv8 Bounding Boxes", use_container_width=True)
                        
                        # Save Detection temporarily for PDF
                        det_temp = os.path.join(temp_dir, "temp_det.jpg")
                        cv2.imwrite(det_temp, cv2.cvtColor(annotated_img, cv2.COLOR_RGB2BGR))
                        
                    # Generate PDF
                    pdf_output_path = os.path.join(temp_dir, f"BrainTumorAI_Report_{patient_name.replace(' ', '_')}.pdf")
                    generate_comprehensive_report(
                        patient_name=patient_name,
                        report_date=report_date.strftime("%Y-%m-%d"),
                        original_image_path=temp_path,
                        classification_class=class_results['predicted_class'],
                        classification_confidence=class_results['confidence'],
                        gradcam_image_path=gradcam_temp,
                        detection_count=len(detections),
                        detection_details=detections,
                        detection_image_path=det_temp,
                        output_path=pdf_output_path
                    )
                    
                    st.markdown("---")
                    st.success("Analysis complete! You can now download the comprehensive medical report.")
                    
                    with open(pdf_output_path, "rb") as pdf_file:
                        pdf_bytes = pdf_file.read()
                        
                    st.download_button(
                        label="📄 Download PDF Report",
                        data=pdf_bytes,
                        file_name=f"BrainTumorAI_Report_{patient_name.replace(' ', '_')}.pdf",
                        mime="application/pdf"
                    )
                else:
                    st.error("Classification failed. Cannot generate report.")
