import os
import cv2
import numpy as np
import torch
from torch.utils.data.dataset import Dataset
import rasterio  # Use rasterio to read tif files
from PIL import Image
import albumentations as A



class UnetDataset(Dataset):
    def __init__(self, annotation_lines, input_shape, num_classes, train, dataset_path):
        super(UnetDataset, self).__init__()
        self.annotation_lines = annotation_lines
        self.length = len(annotation_lines)
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.train = train  # Determine if this is training data
        self.dataset_path = dataset_path

    def __len__(self):
        return self.length

    def rand(self, a=0, b=1):
        return np.random.rand() * (b - a) + a


    def get_random_data_multispectral(self, image_data, label, input_shape, random=True):
        h, w = image_data.shape[:2]
        target_h, target_w = input_shape

        if h != target_h or w != target_w:
            raise ValueError(f"Image size mismatch: input image size is ({h}, {w}), "
                             f"but required size is {input_shape}. Please check dataset consistency.")

        # Convert uint16 to float32 for Albumentations processing
        if image_data.dtype == np.uint16:
            image_data = (image_data.astype(np.float32)) / 65535.0  # Normalize to [0, 1]

        if not random:
            return image_data, label

        transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                ])

        augmented = transform(image=image_data, mask=label)
        image_data = augmented['image']
        label = augmented['mask']

        # Add custom noise (multi-spectral)
        if np.random.rand() < 0.5:
            noise = np.random.normal(0, 0.05, size=image_data.shape)
            image_data = np.clip(image_data + noise, 0, 1)

        if np.random.rand() < 0.5:
            factor = np.random.uniform(0.9, 1.1, size=(image_data.shape[2],))
            image_data = np.clip(image_data * factor.reshape(1, 1, -1), 0, 1)

        # If you need to restore to original format or CHW format later, keep the normalization info
        return image_data, label



    def __getitem__(self, index):
        annotation_line = self.annotation_lines[index]
        name = annotation_line.split()[0]

        #-------------------------------#
        #   Load image from file
        #-------------------------------#
        tif_path = os.path.join(self.dataset_path, "Images", name + ".tif")
        png_path = os.path.join(self.dataset_path, "Labels", name + ".png")

        #-------------------------------#
        #   Use rasterio to read .tif multi-spectral image
        #-------------------------------#
        with rasterio.open(tif_path) as dataset:
            # Read all band data
            bands = [dataset.read(i + 1) for i in range(dataset.count)]
            image_data = np.stack(bands, axis=-1)  # shape: (H, W, C)



        #-------------------------------#
        #   Read label (.png)
        #-------------------------------#
        label = np.array(Image.open(png_path))  # shape: (H, W)

        #-------------------------------#
        #   Data augmentation
        #-------------------------------#
        image_data, label = self.get_random_data_multispectral(
            image_data, label, self.input_shape, random=self.train
        )

        image_data = np.transpose(image_data, (2, 0, 1))  # HWC -> CHW

        #-------------------------------#
        #   Process label
        #-------------------------------#
        label = label.astype(np.int64)
        label[label >= self.num_classes] = self.num_classes

        #-------------------------------#
        #   Convert to one-hot encoding
        #-------------------------------#
        seg_labels = np.eye(self.num_classes + 1)[label.reshape([-1])]
        seg_labels = seg_labels.reshape((
            int(self.input_shape[0]), int(self.input_shape[1]), self.num_classes + 1
        ))

        return image_data, label, seg_labels


def unet_dataset_collate(batch):
    images = []
    pngs = []
    seg_labels = []

    for img, png, labels in batch:
        images.append(img)
        pngs.append(png)
        seg_labels.append(labels)

    images = torch.from_numpy(np.array(images)).type(torch.FloatTensor)
    pngs = torch.from_numpy(np.array(pngs)).long()
    seg_labels = torch.from_numpy(np.array(seg_labels)).type(torch.FloatTensor)

    return images, pngs, seg_labels

