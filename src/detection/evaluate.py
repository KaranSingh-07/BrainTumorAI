import os
import sys
import shutil

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.utils import load_config
from utils.logger import setup_logger

def evaluate_yolo() -> None:
    """Evaluates the trained YOLOv8 model using the validation set."""
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    config_path = os.path.join(base_dir, 'configs', 'detection.yaml')
    config = load_config(config_path)
    
    logger = setup_logger('det_eval', os.path.join(base_dir, 'logs', 'detection_eval.log'))
    
    from ultralytics import YOLO
    
    best_model_path = os.path.join(base_dir, config['paths']['models_dir'], 'train', 'weights', 'best.pt')
    if not os.path.exists(best_model_path):
        logger.error(f"Model checkpoint not found at {best_model_path}")
        sys.exit(1)
        
    logger.info(f"Loading YOLOv8 model from {best_model_path}")
    model = YOLO(best_model_path)
    
    data_yaml_path = os.path.join(base_dir, config['data']['data_yaml'])
    project_dir = os.path.join(base_dir, config['paths']['models_dir'])
    outputs_dir = os.path.join(base_dir, config['paths']['outputs_dir'])
    os.makedirs(outputs_dir, exist_ok=True)
    
    logger.info("Evaluating model...")
    # Run validation
    metrics = model.val(
        data=data_yaml_path,
        project=project_dir,
        name='val',
        exist_ok=True # Overwrite previous val run
    )
    
    logger.info("--- Evaluation Results ---")
    logger.info(f"mAP@0.5: {metrics.box.map50:.4f}")
    logger.info(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    
    # Save the generated plots to outputs/detection
    val_run_dir = os.path.join(project_dir, 'val')
    
    plots_to_copy = [
        'confusion_matrix.png',
        'confusion_matrix_normalized.png',
        'F1_curve.png',
        'PR_curve.png',
        'P_curve.png',
        'R_curve.png'
    ]
    
    for plot_name in plots_to_copy:
        src = os.path.join(val_run_dir, plot_name)
        dst = os.path.join(outputs_dir, plot_name)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            logger.info(f"Copied {plot_name} to {dst}")
            
    # Also copy some sample validation predictions
    for f in os.listdir(val_run_dir):
        if f.startswith('val_batch') and f.endswith('_pred.jpg'):
            src = os.path.join(val_run_dir, f)
            dst = os.path.join(outputs_dir, f)
            shutil.copy2(src, dst)
            logger.info(f"Copied sample prediction {f} to {dst}")
            
    logger.info("Evaluation complete. All metrics and plots saved to outputs/detection/")

if __name__ == '__main__':
    evaluate_yolo()
