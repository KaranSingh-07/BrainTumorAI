import os
import sys
import time
import datetime
import cv2
import numpy as np
from PIL import Image
from fpdf import FPDF
from typing import Dict, Any

# Ensure we can import from src
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if base_dir not in sys.path:
    sys.path.append(base_dir)

from explainability.gradcam import generate_gradcam
from detection.inference import predict_yolo
from segmentation.inference import SegmentationPredictor
from utils.logger import setup_logger

logger = setup_logger('pipeline', os.path.join(base_dir, 'logs', 'pipeline.log'))

def generate_pdf_report(
    report_path: str,
    image_path: str,
    predicted_class: str,
    confidence: float,
    tumor_area_pct: float,
    detections: list,
    gradcam_img_path: str,
    yolo_img_path: str,
    seg_img_path: str
):
    """Generates a structured PDF Medical Report."""
    pdf = FPDF()
    pdf.add_page()
    
    # Title
    pdf.set_font("Helvetica", style="B", size=16)
    pdf.cell(0, 10, "Brain Tumor Analysis Report", new_x="LMARGIN", new_y="NEXT", align='C')
    pdf.ln(5)
    
    # Patient / Session Info
    pdf.set_font("Helvetica", size=10)
    pdf.cell(0, 5, f"Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 5, f"Source Image: {os.path.basename(image_path)}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(10)
    
    # Classification Results
    pdf.set_font("Helvetica", style="B", size=12)
    pdf.cell(0, 8, "1. Classification", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=11)
    pdf.cell(0, 6, f"Diagnosis: {predicted_class.upper()}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, f"Confidence: {confidence:.2%}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)
    
    # Segmentation Results
    pdf.set_font("Helvetica", style="B", size=12)
    pdf.cell(0, 8, "2. Segmentation", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=11)
    pdf.cell(0, 6, f"Estimated Tumor Area: {tumor_area_pct:.2f}% of total brain region", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)
    
    # Detection Results
    pdf.set_font("Helvetica", style="B", size=12)
    pdf.cell(0, 8, "3. Detection & Localization", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=11)
    if not detections:
        pdf.cell(0, 6, "No bounding boxes detected.", new_x="LMARGIN", new_y="NEXT")
    else:
        for i, det in enumerate(detections):
            # YOLO det format in dict: box=[x1,y1,x2,y2], conf, class_name
            box = det.get('box', [0,0,0,0])
            box_str = f"({int(box[0])}, {int(box[1])}, {int(box[2])}, {int(box[3])})"
            pdf.cell(0, 6, f"Tumor {i+1}: {det['class_name']} (Conf: {det['confidence']:.2f}) | Box: {box_str}", new_x="LMARGIN", new_y="NEXT")
            
            # Simple estimated diameter based on bounding box width/height in pixels
            width = box[2] - box[0]
            height = box[3] - box[1]
            diameter = max(width, height)
            pdf.cell(0, 6, f"   Estimated Diameter (pixels): {int(diameter)}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(10)
    
    # Recommendations
    pdf.set_font("Helvetica", style="B", size=12)
    pdf.cell(0, 8, "Recommendation:", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", style="I", size=11)
    if "no_tumor" in predicted_class.lower() or "normal" in predicted_class.lower():
        pdf.cell(0, 6, "No clear tumor detected. Routine checkup advised.", new_x="LMARGIN", new_y="NEXT")
    else:
        pdf.cell(0, 6, "Consult neurologist or oncologist immediately for detailed clinical correlation.", new_x="LMARGIN", new_y="NEXT")
        
    pdf.add_page()
    pdf.set_font("Helvetica", style="B", size=14)
    pdf.cell(0, 10, "Visual Analysis", new_x="LMARGIN", new_y="NEXT", align='C')
    pdf.ln(5)
    
    # Original Image
    pdf.set_font("Helvetica", size=11)
    pdf.cell(0, 6, "Original MRI:", new_x="LMARGIN", new_y="NEXT")
    pdf.image(image_path, x=15, w=80)
    pdf.ln(5)
    
    # Grad-CAM
    pdf.cell(0, 6, "Explainability (Grad-CAM):", new_x="LMARGIN", new_y="NEXT")
    if os.path.exists(gradcam_img_path):
        pdf.image(gradcam_img_path, x=15, w=80)
    pdf.ln(5)
    
    pdf.add_page()
    
    # Detection
    pdf.cell(0, 6, "YOLO Detection:", new_x="LMARGIN", new_y="NEXT")
    if os.path.exists(yolo_img_path):
        pdf.image(yolo_img_path, x=15, w=80)
    pdf.ln(5)
    
    # Segmentation
    pdf.cell(0, 6, "U-Net Segmentation:", new_x="LMARGIN", new_y="NEXT")
    if os.path.exists(seg_img_path):
        pdf.image(seg_img_path, x=15, w=80)
        
    pdf.output(report_path)


def analyze_mri(image_path: str) -> Dict[str, Any]:
    """
    Unified pipeline to run classification, detection, and segmentation on an MRI image.
    Generates visual outputs and a PDF report, saving them in a timestamped folder.
    """
    start_time = time.time()
    logger.info(f"Starting unified analysis for {image_path}")
    
    # Create outputs session directory
    session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(base_dir, "outputs", session_id)
    os.makedirs(output_dir, exist_ok=True)
    
    # Helper to save RGB numpy arrays
    def save_rgb(img_array, path):
        bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        cv2.imwrite(path, bgr)
    
    results = {}
    
    # 1. Classification & Explainability
    import matplotlib
    matplotlib.use('Agg') # non-interactive
    gradcam_res = generate_gradcam(image_path)
    
    if gradcam_res:
        results['predicted_class'] = gradcam_res['predicted_class']
        results['confidence'] = gradcam_res['confidence']
        
        # Save Grad-CAM overlay
        gradcam_path = os.path.join(output_dir, "gradcam.jpg")
        overlay_uint8 = (gradcam_res['overlay'] * 255).astype(np.uint8)
        save_rgb(overlay_uint8, gradcam_path)
        results['gradcam_path'] = gradcam_path
    else:
        results['predicted_class'] = "Unknown"
        results['confidence'] = 0.0
        results['gradcam_path'] = ""

    # 2. YOLO Detection
    detections, annotated_img = predict_yolo(image_path, save_visualization=False)
    results['bounding_boxes'] = detections
    yolo_path = os.path.join(output_dir, "detection.jpg")
    save_rgb(annotated_img, yolo_path)
    results['yolo_path'] = yolo_path
    
    # 3. U-Net Segmentation
    predictor = SegmentationPredictor()
    binary_mask, prob_map = predictor.predict(image_path)
    
    total_pixels = binary_mask.size
    tumor_pixels = np.sum(binary_mask)
    tumor_area_pct = (tumor_pixels / total_pixels) * 100 if total_pixels > 0 else 0.0
    results['tumor_area_pct'] = tumor_area_pct
    
    # Create segmentation overlay
    orig_img = cv2.imread(image_path)
    orig_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
    
    # Resize mask to original image size if necessary
    if binary_mask.shape != orig_rgb.shape[:2]:
        binary_mask = cv2.resize(binary_mask, (orig_rgb.shape[1], orig_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        
    overlay = orig_rgb.copy()
    overlay[binary_mask == 1] = [255, 0, 0] # Red mask
    seg_blended = cv2.addWeighted(overlay, 0.5, orig_rgb, 0.5, 0)
    
    seg_path = os.path.join(output_dir, "segmentation.jpg")
    save_rgb(seg_blended, seg_path)
    results['segmentation_path'] = seg_path
    
    # 4. Generate PDF Report
    pdf_path = os.path.join(output_dir, "Medical_Report.pdf")
    try:
        generate_pdf_report(
            report_path=pdf_path,
            image_path=image_path,
            predicted_class=results['predicted_class'],
            confidence=results['confidence'],
            tumor_area_pct=tumor_area_pct,
            detections=detections,
            gradcam_img_path=results.get('gradcam_path', ''),
            yolo_img_path=yolo_path,
            seg_img_path=seg_path
        )
        results['report_pdf_path'] = pdf_path
    except Exception as e:
        logger.error(f"Failed to generate PDF report: {e}")
        results['report_pdf_path'] = ""
    
    # Time
    elapsed = time.time() - start_time
    results['processing_time'] = elapsed
    logger.info(f"Pipeline completed in {elapsed:.2f}s")
    
    return results
