
import os
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import torch
import torch.nn.functional as F
import cv2
import shutil
import numpy as np
import scipy.signal
import rasterio  # Used for reading multi-spectral images
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from PIL import Image

from .utils import preprocess_input_multispectral, resize_image_multispectral
from .utils_metrics import compute_mIoU


# -------- ASCII table helpers for setting.txt --------
_TABLE_COLS = [
    ("Epoch", 7),
    ("mIoU(%)", 9),
    ("Recall(%)", 10),
    ("Precision(%)", 12),
    ("F1(%)", 8),
    ("Accuracy(%)", 12),
]

def _tbl_sep():
    # +-------+---------+-----------+-------------+---------+------------+
    return "+" + "+".join("-" * (w + 2) for _, w in _TABLE_COLS) + "+\n"

def _tbl_header():
    cells = []
    for name, w in _TABLE_COLS:
        cells.append(" " + name.center(w) + " ")
    return "|" + "|".join(cells) + "|\n"

def _tbl_row(values):
    # values: [epoch(int), miou, recall, precision, f1, acc] percentages are floats
    formatted = [
        f"{int(values[0])}".rjust(_TABLE_COLS[0][1]),  # Epoch
        f"{values[1]:.2f}".rjust(_TABLE_COLS[1][1]),   # mIoU(%)
        f"{values[2]:.2f}".rjust(_TABLE_COLS[2][1]),   # Recall(%)
        f"{values[3]:.2f}".rjust(_TABLE_COLS[3][1]),   # Precision(%)
        f"{values[4]:.2f}".rjust(_TABLE_COLS[4][1]),   # F1(%)
        f"{values[5]:.2f}".rjust(_TABLE_COLS[5][1]),   # Accuracy(%)
    ]
    cells = [f" {v} " for v in formatted]
    return "|" + "|".join(cells) + "|\n"
# -----------------------------------------------------


class LossHistory():
    def __init__(self, log_dir, model, input_shape, val_loss_flag=True):
        self.log_dir = log_dir
        self.val_loss_flag = val_loss_flag

        self.losses = []
        if self.val_loss_flag:
            self.val_loss = []

        os.makedirs(self.log_dir, exist_ok=True)
        self.writer = SummaryWriter(self.log_dir)
        try:
            dummy_input = torch.randn(2, 3, input_shape[0], input_shape[1])
            self.writer.add_graph(model, dummy_input)
        except:
            pass

    def append_loss(self, epoch, loss, val_loss=None):
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)

        self.losses.append(loss)
        if self.val_loss_flag:
            self.val_loss.append(val_loss)

        with open(os.path.join(self.log_dir, "epoch_loss.txt"), 'a') as f:
            f.write(str(loss))
            f.write("\n")
        if self.val_loss_flag:
            with open(os.path.join(self.log_dir, "epoch_val_loss.txt"), 'a') as f:
                f.write(str(val_loss))
                f.write("\n")

        self.writer.add_scalar('loss', loss, epoch)
        if self.val_loss_flag:
            self.writer.add_scalar('val_loss', val_loss, epoch)

        self.loss_plot()

    def loss_plot(self):
        iters = range(len(self.losses))

        plt.figure()
        plt.plot(iters, self.losses, 'red', linewidth=2, label='train loss')
        if self.val_loss_flag:
            plt.plot(iters, self.val_loss, 'coral', linewidth=2, label='val loss')

        try:
            if len(self.losses) < 25:
                num = 5
            else:
                num = 15

            plt.plot(iters, scipy.signal.savgol_filter(self.losses, num, 3), 'green', linestyle='--',
                     linewidth=2, label='smooth train loss')
            if self.val_loss_flag:
                plt.plot(iters, scipy.signal.savgol_filter(self.val_loss, num, 3), '#8B4513', linestyle='--',
                         linewidth=2, label='smooth val loss')
        except:
            pass

        plt.grid(True)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend(loc="upper right")

        plt.savefig(os.path.join(self.log_dir, "epoch_loss.png"))

        plt.cla()
        plt.close("all")




class EvalCallback():
    def __init__(self, net, input_shape, num_classes, image_ids, dataset_path, log_dir, cuda,
                 miou_out_path=".temp_miou_out", eval_flag=True, period=1, selected_channels=None):
        super(EvalCallback, self).__init__()

        self.net = net
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.image_ids = image_ids
        self.dataset_path = dataset_path
        self.log_dir = log_dir
        self.cuda = cuda
        self.miou_out_path = miou_out_path
        self.eval_flag = eval_flag
        self.period = period
        self.selected_channels = selected_channels  # New parameter saved as instance variable

        self.image_ids = [image_id.split()[0] for image_id in image_ids]
        self.mious = [0]
        self.epoches = [0]
        self.precisions = [0]
        self.recalls = [0]
        self.f1s= [0]
        self.accuracy = [0]

        # Initialize setting.txt: ASCII table header + separator; compatible with old CSV
        os.makedirs(self.log_dir, exist_ok=True)
        metrics_file = os.path.join(self.log_dir, "setting.txt")
        if not os.path.exists(metrics_file):
            with open(metrics_file, 'w') as f:
                f.write(_tbl_sep())
                f.write(_tbl_header())
                f.write(_tbl_sep())
        else:
            try:
                with open(metrics_file, 'r', encoding='utf-8', errors='ignore') as f:
                    first_char = f.read(1)
                if first_char != '+':
                    bak = metrics_file + ".bak"
                    try:
                        shutil.copyfile(metrics_file, bak)
                    except Exception:
                        pass
                    with open(metrics_file, 'w') as f:
                        f.write(_tbl_sep())
                        f.write(_tbl_header())
                        f.write(_tbl_sep())
            except Exception:
                with open(metrics_file, 'w') as f:
                    f.write(_tbl_sep())
                    f.write(_tbl_header())
                    f.write(_tbl_sep())

        if self.eval_flag:
            with open(os.path.join(self.log_dir, "epoch_miou.txt"), 'a') as f:
                f.write(str(0))
                f.write("\n")

    def get_miou_png(self, image_path):
        """
        Input: path to .tif multi-spectral image
        Output: predicted semantic segmentation image (single channel, pixel values 0 and 1)
        """
        #---------------------------------------------------------#
        #   Use rasterio to read all channels of .tif multi-spectral image
        #---------------------------------------------------------#
        with rasterio.open(image_path) as src:
            image_data = np.stack([src.read(i + 1) for i in range(src.count)], axis=-1)  # (H, W, C)

        if self.selected_channels is not None:
            image_data = image_data[:, :, self.selected_channels]  # (H, W, C_selected)


        original_h, original_w = image_data.shape[:2]

        # #   Add gray bars to image to achieve lossless resize
        # #---------------------------------------------------------#
        # image_data, nw, nh = resize_image_multispectral(image_data, self.input_shape)

        #---------------------------------------------------------#
        #   Normalization (adjust based on your training configuration)
        #---------------------------------------------------------#
        image_data = preprocess_input_multispectral(image_data)

        #---------------------------------------------------------#
        #   Add batch_size and channel dimension (H, W, C) -> (B=1, C, H, W)
        #---------------------------------------------------------#
        image_data = np.transpose(image_data, (2, 0, 1))  # HWC -> CHW
        image_data = np.expand_dims(image_data, 0)  # CHW -> BCHW

        with torch.no_grad():
            images = torch.from_numpy(image_data)
            if self.cuda:
                images = images.cuda()

            pr = self.net(images)[0].cpu().numpy()  # (C, H, W)
            # print(pr.shape)

        #---------------------------------------------------------#
        #   Softmax + argmax to get class
        #---------------------------------------------------------#
        pr = np.transpose(pr, (1, 2, 0))  # (C, H, W) -> (H, W, C)
        pr = F.softmax(torch.tensor(pr), dim=-1).numpy()
        pr = pr.argmax(axis=-1)  # (H, W)

        #---------------------------------------------------------#
        #   Remove gray bar area and restore original size
        #---------------------------------------------------------#
        # pr = pr[int((self.input_shape[0] - nh) // 2): int((self.input_shape[0] - nh) // 2 + nh),
        #         int((self.input_shape[1] - nw) // 2): int((self.input_shape[1] - nw) // 2 + nw)]

        pr_h, pr_w = pr.shape[:2]
        if pr_h != original_h or pr_w != original_w:
            pr = cv2.resize(pr.astype(np.uint8), (original_w, original_h), interpolation=cv2.INTER_NEAREST)
        else:
            pr = pr.astype(np.uint8)

        return Image.fromarray(pr)

    def on_epoch_end(self, epoch, model_eval):
        if epoch % self.period == 0 and self.eval_flag:
            self.net = model_eval
            gt_dir = os.path.join(self.dataset_path, "Labels/")
            pred_dir = os.path.join(self.log_dir, self.miou_out_path, 'detection-results')
            rgb_pred_dir = os.path.join(self.log_dir, self.miou_out_path, 'detection-results-rgb')  # New RGB folder path

            if not os.path.exists(self.miou_out_path):
                os.makedirs(self.miou_out_path)
            if not os.path.exists(pred_dir):
                os.makedirs(pred_dir)
            if not os.path.exists(rgb_pred_dir):
                os.makedirs(rgb_pred_dir)

            print("Get miou.")
            for image_id in tqdm(self.image_ids):
                image_path = os.path.join(self.dataset_path, "Images/" + image_id + ".tif")
                pr_image = self.get_miou_png(image_path)
                pr_image.save(os.path.join(pred_dir, image_id + ".png"))

                pr_image_array = np.array(pr_image)
                rgb_image = np.zeros((pr_image_array.shape[0], pr_image_array.shape[1], 3), dtype=np.uint8)
                rgb_image[pr_image_array == 0] = [0, 0, 0]
                rgb_image[pr_image_array == 1] = [255, 255, 255]
                rgb_pr_image = Image.fromarray(rgb_image)
                rgb_pr_image.save(os.path.join(rgb_pred_dir, image_id + ".png"))

            print("Calculate miou.")
            hist, IoUs, PA_Recall, Precision, F1, Accuracy = compute_mIoU(gt_dir, pred_dir, self.image_ids, self.num_classes, None)

            temp_miou = np.nanmean(IoUs) * 100
            temp_precision = np.nanmean(Precision) * 100
            temp_recall = np.nanmean(PA_Recall) * 100
            temp_f1 = np.nanmean(F1) * 100
            temp_accuracy = np.nanmean(Accuracy) * 100

            self.mious.append(temp_miou)
            self.precisions.append(temp_precision)
            self.recalls.append(temp_recall)
            self.f1s.append(temp_f1)
            self.accuracy.append(temp_accuracy)

            self.epoches.append(epoch)

            # Write mIoU and Precision
            with open(os.path.join(self.log_dir, "epoch_val_miou.txt"), 'a') as f:
                f.write(str(temp_miou))
                f.write("\n")
            with open(os.path.join(self.log_dir, "epoch_val_precision.txt"), 'a') as f:
                f.write(str(temp_precision))
                f.write("\n")
            with open(os.path.join(self.log_dir, "epoch_val_recall.txt"), 'a') as f:
                f.write(str(temp_recall))
                f.write("\n")
            with open(os.path.join(self.log_dir, "epoch_val_f1.txt"), 'a') as f:
                f.write(str(temp_f1))
                f.write("\n")
            with open(os.path.join(self.log_dir, "epoch_val_accuracy.txt"), 'a') as f:
                f.write(str(temp_accuracy))
                f.write("\n")

            # Write setting.txt: ASCII table row + separator
            with open(os.path.join(self.log_dir, "setting.txt"), 'a') as f:
                f.write(_tbl_row([epoch, temp_miou, temp_recall, temp_precision, temp_f1, temp_accuracy]))
                f.write(_tbl_sep())
                # mIoU curve
            plt.figure()
            plt.plot(self.epoches, self.mious, 'red', linewidth=2, label='val_class1_miou')
            plt.grid(True)
            plt.xlabel('Epoch')
            plt.ylabel('Miou')
            plt.title('A Miou Curve')
            plt.legend(loc="upper right")
            plt.savefig(os.path.join(self.log_dir, "epoch_val_miou.png"))
            plt.cla()
            plt.close("all")

            # New: Plot Precision curve
            plt.figure()
            plt.plot(self.epoches, self.precisions, 'blue', linewidth=2, label='val_class1_precision')
            plt.grid(True)
            plt.xlabel('Epoch')
            plt.ylabel('Precision (%)')
            plt.title('Precision Curve')
            plt.legend(loc="upper right")
            plt.savefig(os.path.join(self.log_dir, "epoch_val_precision.png"))
            plt.cla()
            plt.close("all")

            plt.figure()
            plt.plot(self.epoches, self.recalls, 'green', linewidth=2, label='val_class1_recall')
            plt.grid(True)
            plt.xlabel('Epoch')
            plt.ylabel('Recall (%)')
            plt.title('Recall Curve')
            plt.legend(loc="upper right")
            plt.savefig(os.path.join(self.log_dir, "epoch_val_recall.png"))
            plt.cla()
            plt.close("all")

            plt.figure()
            plt.plot(self.epoches, self.f1s, 'orange', linewidth=2, label='val_class1_f1')
            plt.grid(True)
            plt.xlabel('Epoch')
            plt.ylabel('F1 Score (%)')
            plt.title('F1 Score Curve')
            plt.legend(loc="upper right")
            plt.savefig(os.path.join(self.log_dir, "epoch_val_f1.png"))
            plt.cla()
            plt.close("all")

            plt.figure()
            plt.plot(self.epoches, self.accuracy, 'purple', linewidth=2, label='val_class1_accuracy')
            plt.grid(True)
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy (%)')
            plt.title('Accuracy Curve')
            plt.legend(loc="upper right")
            plt.savefig(os.path.join(self.log_dir, "epoch_val_accuracy.png"))
            plt.cla()
            plt.close("all")

            # New: Plot confusion matrix
            plt.figure(figsize=(10, 8))
            plt.imshow(hist, interpolation='nearest', cmap=plt.cm.Blues)
            plt.title('Confusion Matrix')
            plt.colorbar()

            # Add text annotations
            thresh = hist.max() / 2.
            for i, j in np.ndindex(hist.shape):
                plt.text(j, i, format(hist[i, j], 'd'),
                         horizontalalignment="center",
                         color="white" if hist[i, j] > thresh else "black")

            # Set axis labels
            tick_marks = np.arange(self.num_classes)
            plt.xticks(tick_marks)
            plt.yticks(tick_marks)
            plt.xlabel('Predicted Label')
            plt.ylabel('True Label')

            # Save confusion matrix (overwrites each time, keeps only the latest)
            plt.tight_layout()
            plt.savefig(os.path.join(self.log_dir, "confusion_matrix.png"))
            plt.cla()
            plt.close("all")


            print("Get miou and precision done.")
            shutil.rmtree(self.miou_out_path)

    def apply_colormap(self, probabilities, colormap='viridis'):
        """
        Apply soft color mapping to probability map

        Parameters:
        probabilities -- probability map (H, W)
        colormap -- color mapping scheme

        Returns:
        colored_heatmap -- RGB format heatmap (H, W, 3)
        """
        # Ensure probability values are in 0-1 range
        probabilities = np.clip(probabilities, 0, 1)

        # Use matplotlib's colormap
        if colormap == 'soft_blue':
            # Custom soft blue gradient
            colors = [(1, 1, 1), (0.7, 0.85, 1), (0.4, 0.7, 1), (0.1, 0.55, 1), (0, 0.4, 0.8)]
            cmap = mcolors.LinearSegmentedColormap.from_list('soft_blue', colors)
        elif colormap == 'soft_red':
            # Custom soft red gradient
            colors = [(1, 1, 1), (1, 0.85, 0.85), (1, 0.7, 0.7), (1, 0.5, 0.5), (0.8, 0.2, 0.2)]
            cmap = mcolors.LinearSegmentedColormap.from_list('soft_red', colors)
        elif colormap == 'soft_green':
            # Custom soft green gradient
            colors = [(1, 1, 1), (0.85, 1, 0.85), (0.7, 1, 0.7), (0.5, 0.9, 0.5), (0.3, 0.7, 0.3)]
            cmap = mcolors.LinearSegmentedColormap.from_list('soft_green', colors)
        elif colormap == 'soft_purple':
            # Custom soft purple gradient
            colors = [(1, 1, 1), (0.9, 0.85, 1), (0.8, 0.7, 1), (0.7, 0.5, 0.9), (0.6, 0.3, 0.8)]
            cmap = mcolors.LinearSegmentedColormap.from_list('soft_purple', colors)
        elif colormap == 'soft_orange':
            # Custom soft orange gradient
            colors = [(1, 1, 1), (1, 0.9, 0.8), (1, 0.8, 0.6), (1, 0.7, 0.4), (0.9, 0.5, 0.2)]
            cmap = mcolors.LinearSegmentedColormap.from_list('soft_orange', colors)
        else:
            # Use matplotlib's built-in colormap
            cmap = plt.get_cmap(colormap)

        # Apply colormap
        colored = cmap(probabilities)

        # Convert to 0-255 RGB values
        colored_heatmap = (colored[:, :, :3] * 255).astype(np.uint8)

        return colored_heatmap

    def get_binary_and_heatmap(self, image_path, colormap='viridis'):
        """
        Input: path to .tif multi-spectral image
        Output: binary segmentation image (PIL.Image) and heatmap (PIL.Image)

        colormap options:
        - 'viridis': soft gradient from purple to yellow (default)
        - 'plasma': gradient from purple to pink to yellow
        - 'inferno': gradient from black to red to yellow
        - 'magma': gradient from black to purple to white
        - 'coolwarm': gradient from blue to red
        - 'soft_blue': custom soft blue
        - 'soft_red': custom soft red
        - 'soft_green': custom soft green
        - 'soft_purple': custom soft purple
        - 'soft_orange': custom soft orange
        """
        # Read image
        with rasterio.open(image_path) as src:
            image_data = np.stack([src.read(i + 1) for i in range(src.count)], axis=-1)

        if self.selected_channels is not None:
            image_data = image_data[:, :, self.selected_channels]

        original_h, original_w = image_data.shape[:2]

        # Preprocessing
        image_data = preprocess_input_multispectral(image_data)
        image_data = np.transpose(image_data, (2, 0, 1))
        image_data = np.expand_dims(image_data, 0)

        with torch.no_grad():
            images = torch.from_numpy(image_data)
            if self.cuda:
                images = images.cuda()
            output = self.net(images)[0].cpu().numpy()  # (C, H, W)

        # Binary part
        pr_binary = np.transpose(output, (1, 2, 0))  # (C, H, W) -> (H, W, C)
        pr_binary = F.softmax(torch.tensor(pr_binary), dim=-1).numpy()
        pr_binary = pr_binary.argmax(axis=-1)  # (H, W)

        # Resize binary image
        pr_binary_h, pr_binary_w = pr_binary.shape[:2]
        if pr_binary_h != original_h or pr_binary_w != original_w:
            pr_binary = cv2.resize(pr_binary.astype(np.uint8),
                                   (original_w, original_h),
                                   interpolation=cv2.INTER_NEAREST)
        else:
            pr_binary = pr_binary.astype(np.uint8)
        binary_image = Image.fromarray(pr_binary)

        # Heatmap part
        # Extract road class confidence (assuming road is class 1)
        road_confidence = output[1]
        # Normalize to 0-1 range
        road_confidence = (road_confidence - np.min(road_confidence)) / \
                          (np.max(road_confidence) - np.min(road_confidence) + 1e-8)

        # Apply soft colormap
        heatmap = self.apply_colormap(road_confidence, colormap)

        # Resize heatmap
        if heatmap.shape[0] != original_h or heatmap.shape[1] != original_w:
            heatmap = cv2.resize(heatmap, (original_w, original_h),
                                 interpolation=cv2.INTER_LINEAR)

        heatmap_image = Image.fromarray(heatmap)

        return binary_image, heatmap_image
