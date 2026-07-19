import os
import sys
import zipfile
import shutil
import urllib.request
import argparse
from pathlib import Path

# Set up project root path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"

# Default target paths
TARGETS = {
    "classification": MODELS_DIR / "classification" / "efficientnet_best.pth",
    "segmentation": MODELS_DIR / "segmentation" / "best_model.pth",
    "detection": MODELS_DIR / "detection" / "train" / "weights" / "best.pt",
}

def download_file(url: str, dest_path: Path):
    """Downloads a file from a URL with a progress bar."""
    print(f"Downloading from {url}...")
    
    # Try importing tqdm for a nice progress bar if available
    try:
        from tqdm import tqdm
        
        class DownloadProgressBar(tqdm):
            def update_to(self, b=1, bsize=1, tsize=None):
                if tsize is not None:
                    self.total = tsize
                self.update(b * bsize - self.n)
                
        with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=url.split('/')[-1]) as t:
            urllib.request.urlretrieve(url, filename=dest_path, reporthook=t.update_to)
    except ImportError:
        # Fallback to standard urlretrieve without tqdm progress bar
        def report_hook(block_num, block_size, total_size):
            read_so_far = block_num * block_size
            if total_size > 0:
                percent = read_so_far * 1e2 / total_size
                sys.stdout.write(f"\rDownloading: {percent:.1f}% ({read_so_far / (1024*1024):.1f}MB of {total_size / (1024*1024):.1f}MB)")
                sys.stdout.flush()
            else:
                sys.stdout.write(f"\rDownloading: {read_so_far / (1024*1024):.1f}MB...")
                sys.stdout.flush()
        
        urllib.request.urlretrieve(url, filename=dest_path, reporthook=report_hook)
        print()

def organize_extracted_files(extract_dir: Path):
    """Inspects the extracted directory and copies models to their correct target paths."""
    print("Organizing model files...")
    
    # Search recursively for model files
    all_files = list(extract_dir.rglob("*"))
    
    classification_src = None
    segmentation_src = None
    detection_src = None
    
    for f in all_files:
        if f.is_dir():
            continue
        
        name = f.name.lower()
        rel_path = f.relative_to(extract_dir).as_posix().lower()
        
        # Classification model check
        if f.suffix in [".pth", ".pt"] and ("classification" in rel_path or "efficientnet" in name):
            classification_src = f
        
        # Segmentation model check
        elif f.suffix in [".pth", ".pt"] and ("segmentation" in rel_path or "unet" in name or "best_model" in name):
            segmentation_src = f
            
        # Detection model check
        elif f.suffix in [".pt"] and ("detection" in rel_path or "yolo" in name or "best" in name) and "yolov8n.pt" not in name:
            detection_src = f

    # If simple checks failed, try name-based fallbacks
    if not classification_src:
        # Find any pth file containing 'class' or 'efficient'
        for f in all_files:
            if f.suffix == ".pth" and ("class" in f.name.lower() or "efficient" in f.name.lower()):
                classification_src = f
                break
                
    if not segmentation_src:
        # Find any pth file containing 'seg' or 'unet'
        for f in all_files:
            if f.suffix == ".pth" and ("seg" in f.name.lower() or "unet" in f.name.lower()):
                segmentation_src = f
                break
                
    if not detection_src:
        # Find any pt file containing 'detect' or 'yolo' or 'best'
        for f in all_files:
            if f.suffix == ".pt" and ("detect" in f.name.lower() or "yolo" in f.name.lower() or "best" in f.name.lower()) and "yolov8n.pt" not in f.name.lower():
                detection_src = f
                break

    # Copy files if found
    copied_any = False
    
    if classification_src:
        TARGETS["classification"].parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(classification_src, TARGETS["classification"])
        print(f"-> Copied classification model to {TARGETS['classification'].relative_to(PROJECT_ROOT)}")
        copied_any = True
    else:
        print("x Classification model not detected in the ZIP archive.")
        
    if segmentation_src:
        TARGETS["segmentation"].parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(segmentation_src, TARGETS["segmentation"])
        print(f"-> Copied segmentation model to {TARGETS['segmentation'].relative_to(PROJECT_ROOT)}")
        copied_any = True
    else:
        print("x Segmentation model not detected in the ZIP archive.")
        
    if detection_src:
        TARGETS["detection"].parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(detection_src, TARGETS["detection"])
        print(f"-> Copied detection model to {TARGETS['detection'].relative_to(PROJECT_ROOT)}")
        copied_any = True
    else:
        print("x Detection model not detected in the ZIP archive.")
        
    if not copied_any:
        print("WARNING: No models could be automatically matched and copied. Please extract the ZIP manually into the models/ directory.")

def main():
    parser = argparse.ArgumentParser(description="Download and organize model weights for Brain Tumor AI.")
    parser.add_argument("--url", type=str, help="URL to download the models ZIP archive from.")
    parser.add_argument("--local_zip", type=str, help="Path to a local ZIP archive containing the models (saves downloading).")
    
    args = parser.parse_args()
    
    temp_dir = MODELS_DIR / "temp_extract"
    temp_zip = MODELS_DIR / "temp_models.zip"
    
    try:
        MODELS_DIR.mkdir(exist_ok=True)
        
        # Determine source zip
        zip_path = None
        if args.local_zip:
            local_path = Path(args.local_zip)
            if not local_path.exists():
                print(f"Error: Local zip file '{args.local_zip}' not found.")
                return
            zip_path = local_path
            print(f"Using local ZIP archive: {zip_path}")
        elif args.url:
            zip_path = temp_zip
            download_file(args.url, zip_path)
        else:
            print("Error: You must provide either a remote URL (--url <URL>) or a local ZIP path (--local_zip <PATH>).")
            print("Example:")
            print("  python src/utils/download_models.py --local_zip models.zip")
            print("  python src/utils/download_models.py --url https://github.com/username/repo/releases/download/v1.0/models.zip")
            return
            
        # Extract ZIP
        print(f"Extracting archive to {temp_dir}...")
        temp_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(temp_dir)
            
        # Organize models
        organize_extracted_files(temp_dir)
        
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        # Clean up temporary files
        if temp_dir.exists():
            print("Cleaning up temporary directories...")
            shutil.rmtree(temp_dir)
        if temp_zip.exists():
            temp_zip.unlink()
            
    print("Done!")

if __name__ == "__main__":
    main()
