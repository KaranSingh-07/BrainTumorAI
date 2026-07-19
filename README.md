# Brain Tumor AI: Comprehensive Medical Analysis Pipeline

![BrainTumorAI](https://img.shields.io/badge/AI-Medical_Imaging-0052cc?style=for-the-badge&logo=artificial-intelligence)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)

An end-to-end, enterprise-grade Machine Learning pipeline for brain tumor analysis using Deep Learning. This project tackles the complexities of neurological image analysis by splitting the problem into three distinct computer vision tasks: **Classification**, **Detection**, and **Semantic Segmentation**. 

Designed with software engineering best practices, it features modular architecture, centralized YAML configurations, unified logging, and a clinical-style PDF report generator.

---

## 🧠 Project Architecture

The system is built on a modular pipeline architecture that ingests raw MRI scans and processes them through specialized neural networks, aggregating the results into a unified clinician dashboard.

```mermaid
graph TD
    A[Raw MRI Scans] --> B[Preprocessing & Augmentation]
    B --> C{Analysis Pipeline}
    
    C -->|Phase 1: Classification| D[EfficientNet-B0]
    C -->|Phase 2: Detection| E[Ultralytics YOLOv8]
    C -->|Phase 3: Segmentation| F[Attention U-Net]
    
    D --> G[Grad-CAM Heatmap Overlay]
    E --> H[Bounding Box Coordinates]
    F --> I[Pixel-level Tissue Mask]
    
    G --> J[Streamlit Dashboard UI]
    H --> J
    I --> J
    
    J --> K[fpdf2 Medical Report Generator]
    K --> L[Downloadable PDF Report]
```

---

## 🔬 Core Technologies & Frameworks

This project leverages state-of-the-art libraries to ensure high performance, accuracy, and maintainability.

| Technology | Purpose in Project |
|:---|:---|
| **PyTorch** | The backbone deep learning framework. Used to construct, train, and evaluate the custom `Attention U-Net` and fine-tune the `EfficientNet-B0` architecture. |
| **Ultralytics (YOLOv8)** | Powers the Object Detection pipeline. Chosen for its real-time inference speed and extreme accuracy in localizing tumors via bounding boxes. |
| **Streamlit** | Powers the interactive web application interface. Allows users to easily upload MRIs, run inferences in real-time, and visualize overlays without needing terminal commands. |
| **OpenCV (`cv2`)** | The core image processing library. Used for reading/writing MRI scans, resizing, applying color maps (for Grad-CAM), and blending visual overlays seamlessly. |
| **Albumentations** | A highly optimized image augmentation library. Used during the training pipelines to apply random rotations, flips, and contrast shifts to prevent model overfitting. |
| **FPDF2 (`fpdf2`)** | Used in the backend to dynamically generate stylized, clinical-grade PDF reports containing patient metadata, predictions, and model visualizations. |
| **Scikit-Learn** | Utilized in the data preprocessing stages to cleanly stratify and split raw datasets into balanced `train`, `validation`, and `test` subsets. |

---

## 📁 Repository Structure

```text
brain_tumor_ai/
│
├── configs/                 # Centralized YAML configs for hyperparameters
├── data/                    # Raw and preprocessed dataset directories
├── models/                  # Checkpoint and weight files (.pth, .pt)
├── results/                 # Final evaluation metrics, graphs, and matrices
│
├── src/
│   ├── preprocessing/       # MRI cleaning, resizing, and Albumentation pipelines
│   ├── classification/      # EfficientNet-B0 model definitions, train & eval loops
│   ├── detection/           # YOLOv8 integration and inference logic
│   ├── segmentation/        # Attention U-Net architecture and Dice/BCE loss functions
│   ├── explainability/      # Grad-CAM logic for visual AI transparency
│   ├── utils/               # Shared logic (logger, config loader, random seeds)
│   └── app/                 # Streamlit UI (app.py) and PDF Generator (report_generator.py)
│
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```

---

## 🚀 The Three Phases of Analysis

### Phase 1: Tumor Classification & Explainability
Identifies the presence and type of brain tumors across 4 classes: **Glioma, Meningioma, Pituitary, or No Tumor**.
*   **Model**: `EfficientNet-B0`. Chosen for its optimal balance of high accuracy and low parameter count.
*   **Explainable AI**: Integrates **Grad-CAM** (Gradient-weighted Class Activation Mapping) to highlight the specific pixel regions the model focused on to make its diagnosis, ensuring transparency for medical professionals.

### Phase 2: Tumor Localization (Object Detection)
Automatically detects tumors and draws precise bounding boxes around them.
*   **Model**: `YOLOv8n` (Ultralytics). 
*   **Performance**: Optimized to output confidence scores alongside bounding box coordinates, allowing rapid localization of malignant regions.

### Phase 3: Semantic Segmentation
Provides pixel-perfect boundaries of the tumor mass, critical for surgical planning or calculating tumor volume.
*   **Model**: Custom-built `Attention U-Net`. 
*   **Loss Function**: Trained using a combined **Dice Loss + Binary Cross Entropy (BCE) Loss** to elegantly handle severe class imbalances (where background pixels heavily outnumber tumor pixels).

---

## 💻 Getting Started

### 1. Installation
Clone the repository and install the dependencies:
```bash
git clone https://github.com/KaranSingh-07/BrainTumorAI.git
cd BrainTumorAI
pip install -r requirements.txt
```

### 2. Dataset & Model Weights
*   **Data**: Ensure your data is placed in the `data/` directory. Use the scripts in `src/preprocessing/` to automate data splitting.
*   **Weights**: Pre-trained model weights should be placed in their respective `models/` subdirectories. *(Note: Large model weights are excluded from version control).*

### 3. Launching the Web Application
The project includes a unified, fully-styled Streamlit dashboard for medical professionals to upload MRIs and generate comprehensive PDF reports.

```bash
python -m streamlit run src/app/app.py
```
**Features of the App:**
*   **Unified Pipeline**: The *Comprehensive Analysis* mode automatically runs both the Classification (Grad-CAM) and YOLOv8 Detection pipelines simultaneously.
*   **PDF Report Generation**: Inputs for Patient Name and Date are dynamically baked into a polished, downloadable PDF containing model predictions and visual overlays.

---

## ⚙️ Configuration & Logging
To ensure reproducibility and ease of experimentation, all hyperparameter settings (batch size, learning rates, epochs, image dimensions) are completely decoupled from the codebase.
*   Modify `configs/classification.yaml`, `detection.yaml`, or `segmentation.yaml` to experiment with new settings without touching python code.
*   All training and inference events are safely logged to the `logs/` directory using Python's native `logging` module (`src/utils/logger.py`).

## 📄 License
This project is licensed under the MIT License.
