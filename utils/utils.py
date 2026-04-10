import random

import cv2
import numpy as np
import torch
from PIL import Image
from functools import partial

#---------------------------------------------------------#
#   Convert image to RGB to prevent grayscale image errors during prediction.
#   This code only supports RGB image prediction, all other image types are converted to RGB
#---------------------------------------------------------#
def cvtColor(image):
    if len(np.shape(image)) == 3 and np.shape(image)[2] == 3:
        return image 
    else:
        image = image.convert('RGB')
        return image 

#---------------------------------------------------#
#   Resize input image
#---------------------------------------------------#
def resize_image(image, size):
    iw, ih  = image.size
    w, h    = size

    scale   = min(w/iw, h/ih)
    nw      = int(iw*scale)
    nh      = int(ih*scale)

    image   = image.resize((nw,nh), Image.BICUBIC)
    new_image = Image.new('RGB', size, (128,128,128))
    new_image.paste(image, ((w-nw)//2, (h-nh)//2))

    return new_image, nw, nh

import albumentations as A

def resize_image_multispectral(image, target_size):
    transform = A.Compose([
        A.LongestMaxSize(max_size=min(target_size)),
        A.PadIfNeeded(
            min_height=target_size[0],
            min_width=target_size[1],
            border_mode=cv2.BORDER_CONSTANT,
            value=0
        )
    ])

    transformed = transform(image=image)
    transformed_image = transformed["image"]

    # Calculate scaled nw, nh
    ih, iw = image.shape[:2]
    h, w = transformed_image.shape[:2]
    if iw / ih > w / h:
        nw = w
        nh = int(ih * w / iw)
    else:
        nh = h
        nw = int(iw * h / ih)

    return transformed_image, nw, nh


def preprocess_input_multispectral(x):
    x = x.astype(np.float32) / 65535.0  # Normalize 16-bit data to [0, 1]
    return x

def preprocess_input_rgb(x):
    x = x.astype(np.float32) / 255.0  # Normalize 16-bit data to [0, 1]
    return x

#---------------------------------------------------#
#   Get learning rate
#---------------------------------------------------#
def get_lr(optimizer):
    for param_group in optimizer.param_groups:
        return param_group['lr']

#---------------------------------------------------#
#   Set seed
#---------------------------------------------------#
def seed_everything(seed=11):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

#---------------------------------------------------#
#   Set Dataloader seed
#---------------------------------------------------#
def worker_init_fn(worker_id, rank, seed):
    worker_seed = rank + seed
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)

def preprocess_input(image):
    image /= 255.0
    return image


def count_parameters(model):
    """
    Calculate model parameters and return in millions (M)
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Convert to millions and format as string
    total_params_m = total_params / 1e6
    trainable_params_m = trainable_params / 1e6

    return f"{total_params_m:.2f}M", f"{trainable_params_m:.2f}M"


def show_config(**kwargs):
    print('Configurations:')
    print('-' * 70)
    print('|%25s | %40s|' % ('keys', 'values'))
    print('-' * 70)
    for key, value in kwargs.items():
        print('|%25s | %40s|' % (str(key), str(value)))
    print('-' * 70)

def download_weights(backbone, model_dir="./model_data"):
    import os
    from torch.hub import load_state_dict_from_url
    
    download_urls = {
        'vgg'       : 'https://download.pytorch.org/models/vgg16-397923af.pth',
        'resnet50'  : 'https://s3.amazonaws.com/pytorch/models/resnet50-19c8e357.pth'
    }
    url = download_urls[backbone]
    
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    load_state_dict_from_url(url, model_dir)


def calculate_class_weights(dataset, num_classes=2):
    class_counts = np.zeros(num_classes, dtype=np.int64)

    print("Calculating pixel ratio for each class in training set...")
    for i in range(len(dataset)):
        _, label, _ = dataset[i]
        unique, counts = np.unique(label, return_counts=True)

        for cls, cnt in zip(unique, counts):
            if cls < num_classes:
                class_counts[cls] += cnt

    # Calculate weights (use reciprocal to prevent high weight when some class has few samples)
    weights = 1. / (class_counts + 1e-6)
    weights /= weights.sum()  # Normalize, sum to 1
    print(f"Class pixel counts: {class_counts}")
    print(f"Class weights: {weights}")

    return weights
