import torch
import numpy as np
import cv2
import os
from PIL import Image
from tqdm import tqdm

# Assuming your project structure includes these custom modules
from utils.callbacks import EvalCallback
from nets.MSM_RoadNet import MSM_RoadNet


# =====================================================================
# 1. Utility Functions
# =====================================================================

def convert_to_binary_mask(mask):
    """Convert prediction mask (0,1) to binary visualization (0,255)"""
    if isinstance(mask, Image.Image):
        mask = np.array(mask)
    # Assuming model output: 0 is background, 1 is road
    binary_mask = np.where(mask == 1, 255, 0).astype(np.uint8)
    return Image.fromarray(binary_mask)


# =====================================================================
# 2. Inference Configuration
# =====================================================================

# --- Path Settings ---
# Based on your description, all files are in datasets/final/Images
VOCdevkit_path = 'datasets/final'


# Check if key files/folders exist
allimages_path = os.path.join(VOCdevkit_path, "allimages.txt")
images_dir = os.path.join(VOCdevkit_path, "Images")  # Folder containing .tif files

# Output directory for saving results
pred_dir = 'logs/pred_results'

# Model checkpoint path
model_path = 'logs/MSM_RoadNet/loss_2026_04_09_15_42_25/checkpoint/best_epoch_weights.pth'

# --- Model and Hardware Parameters ---
num_classes = 2
in_channels = 12
input_shape = (128, 128)
Cuda = torch.cuda.is_available()
device = torch.device("cuda" if Cuda else "cpu")

# =====================================================================
# 3. Load Model
# =====================================================================

print(f"Loading model checkpoint: {model_path}")
model = MSM_RoadNet(num_classes=num_classes, in_channels=in_channels)

if os.path.exists(model_path):
    # Use map_location to ensure smooth switching between devices
    pretrained_dict = torch.load(model_path, map_location=device)
    pretrained_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(pretrained_dict, strict=False)
    model = model.to(device).eval()
    print("Model loaded successfully!")
else:
    print(f"[Error] Checkpoint file not found, please check the path: {model_path}")
    exit()

# =====================================================================
# 4. Run Inference on Each Image
# =====================================================================

if not os.path.exists(allimages_path):
    print(f"[Error] Index file not found: {allimages_path}")
    print(f"Please check if allimages.txt exists in this directory")
else:
    # Create output directory
    if not os.path.exists(pred_dir):
        os.makedirs(pred_dir)

    # Read image ID list
    with open(allimages_path, "r") as f:
        image_ids = [line.strip() for line in f.readlines() if line.strip()]

    # Initialize prediction utility class
    # Note: VOCdevkit_path here points to the directory containing allImages folder
    eval_callback = EvalCallback(model, input_shape, num_classes, image_ids, VOCdevkit_path, 'logs/pred_results', Cuda)

    print(f"\n--- Starting inference, {len(image_ids)} images in total ---")

    with torch.no_grad():
        for image_id in tqdm(image_ids, desc="Processing"):
            # Construct TIF image path
            image_path = os.path.join(images_dir, image_id + ".tif")

            if not os.path.exists(image_path):
                print(f"\n[Warning] Skipping non-existent image: {image_path}")
                continue

            # Get inference result using eval_callback (0, 1 matrix)
            pr_image = eval_callback.get_miou_png(image_path)

            # Convert to 0/255 visualization
            result_image = convert_to_binary_mask(pr_image)

            # Save as PNG
            save_path = os.path.join(pred_dir, image_id + ".png")
            result_image.save(save_path)

print(f"\n--- Inference complete! Results saved to: {pred_dir} ---")