================================================================================
MSM_RoadNet: Multispectral Deep Network for Road Extraction
with Application to Temporal Change Detection
================================================================================
Shenghui Wu, Haiyan Fu*, and Yao Tan

Project Description
-------------------
MSM_RoadNet is a specialized deep learning framework for road extraction from
high-resolution remote sensing imagery. The architecture evolves from the U-Net
paradigm, featuring a custom-designed Mamba-based MSMBlock2D module. This module
is engineered to establish spectral-spatial collaborative capability, effectively
integrating multi-channel spectral information with spatial geometric features.
Furthermore, the model incorporates an Asymmetric Spatial Attention Module (ASAM)
with dilated convolutions to capture long-range spatial dependencies,
significantly enhancing feature representation and extraction performance in
complex urban environments.

Project Structure
-----------------
MSM_RoadNet/
├── config/
│   └── config.yaml          # Training configuration
├── datasets/
│   └── final/               # Dataset directory
│       ├── train.txt        # Training sample list
│       ├── val.txt          # Validation sample list
│       └── allimages.txt    # All image list
├── model/
│   └── CBAM.py              # CBAM attention module
├── nets/
│   ├── MSM_RoadNet.py       # Main model architecture
│   └── unet_training.py     # Training utilities
├── mamba/
│   ├── modules/             # Mamba module implementations
│   ├── ops/                 # Operations (Triton, selective scan, etc.)
│   ├── models/              # Model configurations
│   ├── distributed/         # Distributed training utilities
│   └── utils/               # Helper functions
├── utils/
│   ├── callbacks.py         # Training callbacks
│   ├── dataloader.py        # Data loading
│   ├── utils_fit.py         # Training functions
│   ├── utils_metrics.py     # Evaluation metrics
│   └── utils.py             # General utilities
├── train.py                 # Training script
└── inferenceAll.py          # Inference script

Environment Setup
-----------------
This project requires PyTorch and the Mamba library to be installed separately.
Please follow these steps to set up your environment:

1. Install PyTorch (requires CUDA support for GPU training):
   pip install torch torchvision

2. Install the Mamba library:
   pip install causal-conv1d>=1.2.0
   pip install mamba-ssm

3. Install other required packages:
   pip install -r requirements.txt

4. For mixed precision training, ensure PyTorch >= 1.7.1

Training
--------
1. Configure training parameters in config/config.yaml
2. Run training:
   python train.py --config config/config.yaml

Inference
---------
Run inference on test images:
python inferenceAll.py

Model Architecture
------------------
- Backbone: U-Net with Mamba-based feature extraction
- Attention: CBAM (Channel & Spatial attention)
- Loss Functions: Supports Dice Loss, Focal Loss, and Edge Loss
- Input: High-resolution remote sensing images (128x128 default)
- Output: Binary road segmentation masks

Model weights are available at the following link: https://pan.baidu.com/s/18JO3_QHaWTXzkKFrMXBclQ?pwd=qcup

Extraction Code: qcup

Citation
--------
If you use this code in your research, please cite:

Wu S, Fu H, Tan Y. MSM RoadNet: Multispectral Deep Network for Road Extraction
with Application to Temporal Change Detection.

Contact
-------
For any questions, please contact Shenghui Wu (e-mail: 13432442192@163.com)
