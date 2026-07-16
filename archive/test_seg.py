import sys
import os
import torch
from tqdm import tqdm
sys.path.append('src/segmentation')
from dataset import SegmentationDataset
from model import AttentionUNet
from losses import CombinedLoss

DATA_DIR = os.path.join(os.getcwd(), 'data', 'segmentation', 'train')
ds = SegmentationDataset(DATA_DIR, image_size=256, is_train=True)
loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True)

model = AttentionUNet()
criterion = CombinedLoss()

print("Dataset size:", len(ds))
for i, (images, masks) in enumerate(tqdm(loader)):
    try:
        print(f"Batch {i} images shape: {images.shape}, masks shape: {masks.shape}")
        logits = model(images)
        print(f"Batch {i} logits shape: {logits.shape}")
        loss = criterion(logits, masks)
        print(f"Batch {i} loss: {loss.item()}")
        loss.backward()
        print(f"Batch {i} backward success")
        break
    except Exception as e:
        print(f"Exception in batch {i}: {e}")
        import traceback
        traceback.print_exc()
        break
