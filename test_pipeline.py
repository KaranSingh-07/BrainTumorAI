import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from pipeline.unified_pipeline import analyze_mri

def main():
    test_img = r"data\classification\test\glioma_tumor\image(1).jpg"
    print(f"Running test on {test_img}...")
    
    try:
        results = analyze_mri(test_img)
        print("\n--- RESULTS ---")
        print(f"Predicted Class: {results.get('predicted_class')}")
        print(f"Confidence: {results.get('confidence'):.2f}")
        print(f"Tumor Area: {results.get('tumor_area_pct'):.2f}%")
        print(f"Detections: {len(results.get('bounding_boxes', []))}")
        print(f"GradCAM saved: {os.path.exists(results.get('gradcam_path', ''))}")
        print(f"YOLO saved: {os.path.exists(results.get('yolo_path', ''))}")
        print(f"Seg saved: {os.path.exists(results.get('segmentation_path', ''))}")
        print(f"PDF saved: {os.path.exists(results.get('report_pdf_path', ''))}")
        print("PIPELINE SUCCESSFUL!")
    except Exception as e:
        print(f"PIPELINE FAILED with error: {e}")

if __name__ == "__main__":
    main()
