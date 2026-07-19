import os
from fpdf import FPDF
from datetime import datetime

class BrainTumorReport(FPDF):
    def header(self):
        # Header background
        self.set_fill_color(30, 60, 100) # Dark blue medical theme
        self.rect(0, 0, 210, 30, 'F')
        
        # Header text
        self.set_y(10)
        self.set_font("Helvetica", "B", 20)
        self.set_text_color(255, 255, 255)
        self.cell(0, 10, "BrainTumorAI", border=0, align="L")
        
        self.set_font("Helvetica", "I", 12)
        self.cell(0, 10, "Comprehensive Medical Report", border=0, align="R")
        self.ln(25)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

def generate_comprehensive_report(
    patient_name, 
    report_date, 
    original_image_path, 
    classification_class, 
    classification_confidence, 
    gradcam_image_path,
    detection_count,
    detection_details,
    detection_image_path,
    output_path
):
    pdf = BrainTumorReport()
    pdf.add_page()
    
    # Title
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(30, 60, 100)
    pdf.cell(0, 10, "Patient Analysis Report", ln=True, align="C")
    pdf.ln(5)
    
    # Patient Metadata section
    pdf.set_fill_color(240, 248, 255) # Alice Blue background
    pdf.rect(10, pdf.get_y(), 190, 25, 'F')
    
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(0, 0, 0)
    pdf.set_x(15)
    pdf.cell(40, 12, f"Patient Name: ", border=0)
    pdf.set_font("Helvetica", "", 12)
    pdf.cell(50, 12, f"{patient_name}", border=0)
    
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(40, 12, f"Date: ", border=0)
    pdf.set_font("Helvetica", "", 12)
    pdf.cell(50, 12, f"{report_date}", border=0, ln=True)
    
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_x(15)
    pdf.cell(40, 10, f"Report ID: ", border=0)
    pdf.set_font("Helvetica", "", 12)
    pdf.cell(50, 10, f"BTAI-{datetime.now().strftime('%Y%m%d%H%M%S')}", border=0, ln=True)
    pdf.ln(10)
    
    # Original Image
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(30, 60, 100)
    pdf.cell(0, 10, "Original MRI Scan", ln=True)
    pdf.image(original_image_path, w=100)
    pdf.ln(5)
    
    # Classification Results
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(30, 60, 100)
    pdf.cell(0, 10, "1. Tumor Classification & Explainability", ln=True)
    
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(40, 8, "Predicted Class: ")
    pdf.set_font("Helvetica", "", 12)
    pdf.cell(0, 8, f"{classification_class}", ln=True)
    
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(40, 8, "Confidence: ")
    pdf.set_font("Helvetica", "", 12)
    pdf.cell(0, 8, f"{classification_confidence:.2%}", ln=True)
    pdf.ln(5)
    
    pdf.set_font("Helvetica", "I", 11)
    pdf.cell(0, 8, "Grad-CAM Heatmap Overlay:", ln=True)
    if gradcam_image_path and os.path.exists(gradcam_image_path):
        pdf.image(gradcam_image_path, w=120)
    pdf.ln(10)
    
    # Detection Results
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(30, 60, 100)
    pdf.cell(0, 10, "2. Tumor Detection (YOLOv8)", ln=True)
    
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(40, 8, "Tumors Detected: ")
    pdf.set_font("Helvetica", "", 12)
    pdf.cell(0, 8, f"{detection_count}", ln=True)
    
    if detection_count > 0:
        pdf.set_font("Helvetica", "I", 11)
        for i, det in enumerate(detection_details):
            pdf.cell(0, 6, f" - Tumor {i+1}: {det['class_name']} (Confidence: {det['confidence']:.2f})", ln=True)
    pdf.ln(5)
    
    pdf.set_font("Helvetica", "I", 11)
    pdf.cell(0, 8, "Bounding Box Detection Overlay:", ln=True)
    if detection_image_path and os.path.exists(detection_image_path):
        pdf.image(detection_image_path, w=120)
    
    pdf.output(output_path)
    return output_path
