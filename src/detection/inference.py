import os
import sys
import numpy as np
from PIL import Image
import cv2
from typing import Union, List, Dict, Tuple, Any

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.utils import load_config
from utils.logger import setup_logger

# Global variable to cache the model so it isn't reloaded on every inference
_YOLO_MODEL = None

def get_yolo_model() -> Any:
    """Loads and caches the YOLOv8 model."""
    global _YOLO_MODEL
    
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    config_path = os.path.join(base_dir, 'configs', 'detection.yaml')
    config = load_config(config_path)
    
    if _YOLO_MODEL is None:
        from ultralytics import YOLO
        best_model_path = os.path.join(base_dir, config['paths']['models_dir'], 'train', 'weights', 'best.pt')
        if not os.path.exists(best_model_path):
            raise FileNotFoundError(f"YOLOv8 best.pt not found at {best_model_path}")
        _YOLO_MODEL = YOLO(best_model_path)
    return _YOLO_MODEL

def predict_yolo(image_input: Union[str, np.ndarray, Image.Image], save_visualization: bool = True) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """
    Runs YOLOv8 inference on an image.
    Args:
        image_input: Can be a file path (str), a numpy array, or a PIL Image.
        save_visualization (bool): Whether to save the annotated image.
    Returns:
        tuple containing:
            - list of dicts with detections ('box', 'confidence', 'class_id', 'class_name')
            - annotated_image: numpy array (RGB) with bounding boxes drawn
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    config_path = os.path.join(base_dir, 'configs', 'detection.yaml')
    config = load_config(config_path)
    
    logger = setup_logger('det_infer', os.path.join(base_dir, 'logs', 'detection_infer.log'))
    
    model = get_yolo_model()
    
    # Run inference
    results = model(image_input)[0]
    
    detections = []
    for box in results.boxes:
        b = box.xyxy[0].cpu().numpy().tolist() # [x1, y1, x2, y2]
        c = box.conf.item()
        cls_id = int(box.cls.item())
        cls_name = model.names[cls_id]
        
        detections.append({
            'box': b,
            'confidence': c,
            'class_id': cls_id,
            'class_name': cls_name
        })
        
    # Get the annotated image (BGR by default in ultralytics)
    annotated_img_bgr = results.plot()
    annotated_img_rgb = cv2.cvtColor(annotated_img_bgr, cv2.COLOR_BGR2RGB)
    
    if save_visualization:
        out_dir = os.path.join(base_dir, config['paths']['outputs_dir'], 'predictions')
        os.makedirs(out_dir, exist_ok=True)
        
        # Try to extract a filename if it's a string, else use a default
        if isinstance(image_input, str):
            filename = os.path.basename(image_input)
            name, ext = os.path.splitext(filename)
            save_name = f"{name}_pred.jpg"
        else:
            save_name = "prediction.jpg"
            
        save_path = os.path.join(out_dir, save_name)
        # Convert back to BGR for cv2.imwrite
        cv2.imwrite(save_path, annotated_img_bgr)
        logger.info(f"Saved prediction visualization to {save_path}")
        
    return detections, annotated_img_rgb

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Run YOLOv8 inference on a brain MRI image")
    parser.add_argument("image_path", type=str, help="Path to the MRI image file")
    args = parser.parse_args()
    
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    logger = setup_logger('det_infer_cli', os.path.join(base_dir, 'logs', 'detection_infer.log'))
    
    try:
        detections, _ = predict_yolo(args.image_path)
        for d in detections:
            logger.info(f"Found {d['class_name']} with confidence {d['confidence']:.2f} at {d['box']}")
        if not detections:
            logger.info("No tumors detected.")
    except Exception as e:
        logger.error(f"Inference error: {e}")
