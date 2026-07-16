import os
import sys

# Setup paths
base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(base_dir, 'src'))

from explainability.gradcam import generate_gradcam
from detection.inference import predict_yolo
from segmentation.inference import SegmentationPredictor

def verify_all():
    print("--- Starting Verification ---")
    image_path = os.path.join(base_dir, 'data', 'classification', 'test', 'glioma_tumor', 'image(1).jpg')
    
    if not os.path.exists(image_path):
        print(f"Error: Could not find test image at {image_path}")
        return

    print(f"Using test image: {image_path}")

    # 1. Classification & GradCAM
    print("\n1. Verifying Classification & GradCAM...")
    try:
        results = generate_gradcam(image_path)
        if results:
            print(f"SUCCESS: Predicted {results['predicted_class']} with {results['confidence']:.2f} confidence.")
        else:
            print("FAILED: generate_gradcam returned None.")
    except Exception as e:
        print(f"FAILED with exception: {e}")

    # 2. Detection (YOLOv8)
    print("\n2. Verifying Detection (YOLOv8)...")
    try:
        detections, _ = predict_yolo(image_path, save_visualization=False)
        print(f"SUCCESS: Detected {len(detections)} tumors.")
    except Exception as e:
        print(f"FAILED with exception: {e}")

    # 3. Segmentation (U-Net)
    print("\n3. Verifying Segmentation (U-Net)...")
    try:
        predictor = SegmentationPredictor()
        binary_mask, prob_map = predictor.predict(image_path)
        print(f"SUCCESS: Generated mask with shape {binary_mask.shape}")
    except Exception as e:
        print(f"FAILED with exception: {e}")
        
    print("\n--- Verification Complete ---")

if __name__ == "__main__":
    verify_all()
