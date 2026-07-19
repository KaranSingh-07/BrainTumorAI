# Brain Tumor AI Project

An end-to-end Machine Learning pipeline for brain tumor analysis using Deep Learning, spanning classification, detection, and segmentation tasks. The project follows software engineering best practices with modular architecture, central configurations, and unified logging.

## Architecture

```mermaid
graph TD
    A[Raw MRI Images] --> B[Preprocessing]
    B --> C{Task Type}
    
    C -->|Classification| D[EfficientNet-B0]
    C -->|Detection| E[YOLOv8]
    C -->|Segmentation| F[Attention U-Net]
    
    D --> G[Grad-CAM Explainability]
    E --> H[Bounding Boxes]
    F --> I[Pixel-level Masks]
    
    G --> J[Streamlit Dashboard]
    H --> J
    I --> J
```

## Repository Structure

```
brain_tumor_ai/
│
├── configs/                 # YAML configuration files for each task
│   ├── classification.yaml
│   ├── detection.yaml
│   └── segmentation.yaml
│
├── data/
│   ├── classification/      # Binary classification dataset (yes/no tumor)
│   ├── detection/           # Bounding box detection data
│   └── segmentation/        # Pixel-level segmentation masks
│
├── src/
│   ├── preprocessing/       # Code for image cleaning and dataset splits
│   ├── classification/      # Training, evaluation, and inference
│   ├── detection/           # Object detection pipeline (YOLOv8)
│   ├── segmentation/        # Semantic segmentation pipeline (Attention U-Net)
│   ├── explainability/      # Explainable AI scripts (e.g., Grad-CAM)
│   ├── utils/               # Shared utilities (logger, config loader, random seeds)
│   └── app/                 # Streamlit application UI
│
├── models/                  # Checkpoint and weight files
├── logs/                    # Application and training logs
├── outputs/                 # Visualizations and metrics
├── requirements.txt         # Required Python dependencies
└── README.md                # Project documentation
```

## Getting Started

### 1. Installation
Clone this repository and install the dependencies listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 2. Model Weights Setup
Since the trained model weights are around 650 MB (too large for Git), they are excluded from the repository. You can organize them in one of two ways:

#### A. Organize Local ZIP (Recommended if you already have the ZIP)
If you have the `models.zip` file containing your trained weights on your machine, run:
```bash
python src/utils/download_models.py --local_zip path/to/models.zip
```
This will automatically extract and copy the models into their correct directories:
- Classification: `models/classification/efficientnet_best.pth`
- Detection: `models/detection/train/weights/best.pt`
- Segmentation: `models/segmentation/best_model.pth`

#### B. Download from Remote URL
If the model weights are hosted on a public URL (e.g. Hugging Face or a GitHub Release asset), download and extract them automatically by running:
```bash
python src/utils/download_models.py --url <DIRECT_DOWNLOAD_URL>
```

### 3. Dataset Setup
Ensure your data is placed in the `data/` directory according to the structure above. 
- Use `python src/preprocessing/split_dataset.py` for setting up classification splits.
- Use `python src/preprocessing/prepare_segmentation_data.py` for preparing the segmentation dataset.

### 4. Streamlit Application Dashboard
We provide a unified Streamlit dashboard for all three tasks: Classification, Detection, and Segmentation.
```bash
streamlit run src/app/app.py
```
Upload an MRI image, choose the analysis task, and the app will visualize the model's predictions dynamically!

---

## Centralized Configuration and Logging
All models use standardized configurations found in `configs/`. You can adjust hyperparameters, batch sizes, image sizes, and learning rates by editing the respective YAML files.
A robust logging system is implemented in `src/utils/logger.py`. All logs are written to the `logs/` directory and output to the console for tracking training progress and debugging.

---

## Phase 1: Tumor Classification (EfficientNet-B0)
Binary and multi-class classification to identify the presence and type of brain tumors using EfficientNet-B0.

### Training & Evaluation
```bash
# Train the classification model
python src/classification/train.py

# Evaluate the best model
python src/classification/evaluate.py
```

### Explainable AI (Grad-CAM)
Visualize which regions of an MRI image the model focuses on to make its prediction:
```bash
python src/explainability/gradcam.py data/classification/test/glioma/sample.jpg
```

---

## Phase 2: Tumor Localization (YOLOv8)
We use **Ultralytics YOLOv8n** to automatically detect and draw bounding boxes around brain tumors.

### Training & Evaluation
```bash
# Train the detector (uses parameters from configs/detection.yaml)
python src/detection/train_yolo.py

# Evaluate on validation set
python src/detection/evaluate.py
```

### Running Inference & Reporting
```bash
# Run inference on a single image
python src/detection/inference.py data/detection/valid/images/sample.jpg

# Generate a detailed Markdown/JSON metrics report and visualizations
python src/detection/report.py
```

---

## Phase 3: Tumor Semantic Segmentation (Attention U-Net)
Pixel-level semantic segmentation using an **Attention U-Net** implemented from scratch.

### Training & Evaluation
Uses a custom combined **Dice Loss + Binary Cross Entropy (BCE) Loss** to handle class imbalance.

```bash
# Train the U-Net
python src/segmentation/train.py

# Evaluate the model
python src/segmentation/evaluate.py
```

### Visualization & Reporting
To generate Ground Truth vs. Prediction difference overlays and a JSON metrics summary:
```bash
python src/segmentation/report.py
```

## License
MIT License
