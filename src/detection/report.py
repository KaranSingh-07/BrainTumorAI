import os
import sys
import json
import random
import cv2
import glob
import matplotlib.pyplot as plt
from typing import Optional
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.utils import load_config
from utils.logger import setup_logger
from detection.inference import get_yolo_model, predict_yolo

CLASSES = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']
# Colors for classes (BGR)
COLORS = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]

def draw_gt_boxes(image_path: str, label_path: str) -> Optional[np.ndarray]:
    """Draw ground truth YOLO annotations on an image."""
    img = cv2.imread(image_path)
    if img is None:
        return None
    h, w = img.shape[:2]
    
    if os.path.exists(label_path):
        with open(label_path, 'r', encoding='utf-8') as f:
            for line in f.readlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    cls_id = int(parts[0])
                    x_c, y_c, bw, bh = map(float, parts[1:])
                    
                    # Unnormalize
                    x_c, bw = x_c * w, bw * w
                    y_c, bh = y_c * h, bh * h
                    
                    x1 = int(x_c - bw / 2)
                    y1 = int(y_c - bh / 2)
                    x2 = int(x_c + bw / 2)
                    y2 = int(y_c + bh / 2)
                    
                    color = COLORS[cls_id % len(COLORS)]
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    label_text = f"GT: {CLASSES[cls_id]}"
                    cv2.putText(img, label_text, (x1, max(y1 - 5, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def generate_visualizations(num_samples: int = 20) -> None:
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    config_path = os.path.join(base_dir, 'configs', 'detection.yaml')
    config = load_config(config_path)
    logger = setup_logger('det_report', os.path.join(base_dir, 'logs', 'detection_report.log'))
    
    val_images_dir = os.path.join(base_dir, 'data', 'detection', 'valid', 'images')
    val_labels_dir = os.path.join(base_dir, 'data', 'detection', 'valid', 'labels')
    out_dir = os.path.join(base_dir, config['paths']['outputs_dir'], 'visualizations')
    os.makedirs(out_dir, exist_ok=True)
    
    all_images = glob.glob(os.path.join(val_images_dir, '*.jpg'))
    if len(all_images) == 0:
        logger.warning("No images found in validation set.")
        return
        
    sampled_images = random.sample(all_images, min(num_samples, len(all_images)))
    
    logger.info(f"Generating {len(sampled_images)} visualizations...")
    for idx, img_path in enumerate(sampled_images):
        basename = os.path.basename(img_path)
        name, _ = os.path.splitext(basename)
        label_path = os.path.join(val_labels_dir, f"{name}.txt")
        
        # Ground Truth
        gt_img = draw_gt_boxes(img_path, label_path)
        
        # Prediction
        _, pred_img = predict_yolo(img_path, save_visualization=False)
        
        # Stitch side by side
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        if gt_img is not None:
            axes[0].imshow(gt_img)
        axes[0].set_title("Ground Truth")
        axes[0].axis('off')
        
        axes[1].imshow(pred_img)
        axes[1].set_title("Model Prediction")
        axes[1].axis('off')
        
        plt.tight_layout()
        save_path = os.path.join(out_dir, f"comparison_{idx+1:02d}_{name}.png")
        plt.savefig(save_path, bbox_inches='tight')
        plt.close(fig)
        
    logger.info(f"Saved {len(sampled_images)} side-by-side visualizations to {out_dir}")

def export_metrics_summary() -> None:
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    config_path = os.path.join(base_dir, 'configs', 'detection.yaml')
    config = load_config(config_path)
    logger = setup_logger('det_report', os.path.join(base_dir, 'logs', 'detection_report.log'))
    
    model = get_yolo_model()
    data_yaml_path = os.path.join(base_dir, config['data']['data_yaml'])
    
    logger.info("Extracting metrics from validation...")
    metrics = model.val(data=data_yaml_path, exist_ok=True)
    
    mAP50 = float(metrics.box.map50)
    mAP50_95 = float(metrics.box.map)
    precision = float(metrics.box.p.mean())
    recall = float(metrics.box.r.mean())
    f1 = float((2 * precision * recall) / (precision + recall + 1e-6))
    
    summary = {
        "mAP@0.5": mAP50,
        "mAP@0.5:0.95": mAP50_95,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "Classes": CLASSES
    }
    
    out_dir = os.path.join(base_dir, config['paths']['outputs_dir'])
    os.makedirs(out_dir, exist_ok=True)
    
    # Save JSON
    json_path = os.path.join(out_dir, 'metrics_summary.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=4)
        
    # Save Markdown
    md_path = os.path.join(out_dir, 'metrics_summary.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write("# YOLOv8 Detection Metrics Summary\n\n")
        f.write("| Metric | Score |\n")
        f.write("|--------|-------|\n")
        f.write(f"| mAP@0.5 | {mAP50:.4f} |\n")
        f.write(f"| mAP@0.5:0.95 | {mAP50_95:.4f} |\n")
        f.write(f"| Precision | {precision:.4f} |\n")
        f.write(f"| Recall | {recall:.4f} |\n")
        f.write(f"| F1-Score | {f1:.4f} |\n\n")
        f.write(f"Evaluated across {len(CLASSES)} classes: {', '.join(CLASSES)}\n")
        
    logger.info(f"Metrics saved to {json_path} and {md_path}")

if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    logger = setup_logger('det_report', os.path.join(base_dir, 'logs', 'detection_report.log'))
    logger.info("Generating Detection Report and Visualizations...")
    export_metrics_summary()
    generate_visualizations(num_samples=20)
    logger.info("Report generation complete.")
