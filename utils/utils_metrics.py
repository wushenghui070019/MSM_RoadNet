import csv
import os
from os.path import join

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import classification_report


def f_score(inputs, target, beta=1, smooth = 1e-5, threhold = 0.5):
    n, c, h, w = inputs.size()
    nt, ht, wt, ct = target.size()
    if h != ht and w != wt:
        inputs = F.interpolate(inputs, size=(ht, wt), mode="bilinear", align_corners=True)
        
    temp_inputs = torch.softmax(inputs.transpose(1, 2).transpose(2, 3).contiguous().view(n, -1, c),-1)
    temp_target = target.view(n, -1, ct)

    #--------------------------------------------#
    #   Calculate dice coefficient
    #--------------------------------------------#
    temp_inputs = torch.gt(temp_inputs, threhold).float()
    tp = torch.sum(temp_target[...,:-1] * temp_inputs, axis=[0,1])
    fp = torch.sum(temp_inputs                       , axis=[0,1]) - tp
    fn = torch.sum(temp_target[...,:-1]              , axis=[0,1]) - tp

    score = ((1 + beta ** 2) * tp + smooth) / ((1 + beta ** 2) * tp + beta ** 2 * fn + fp + smooth)
    score = torch.mean(score)
    return score

# Label width W, height H
def fast_hist(a, b, n):
    #--------------------------------------------------------------------------------#
    #   a is the label converted to 1D array, shape (H×W,); b is the prediction result converted to 1D array, shape (H×W,)
    #--------------------------------------------------------------------------------#
    k = (a >= 0) & (a < n)
    #--------------------------------------------------------------------------------#
    #   np.bincount counts occurrences of each number from 0 to n**2-1, returns array shape (n, n)
    #   In the result, diagonal elements are correctly classified pixels
    #--------------------------------------------------------------------------------#
    return np.bincount(n * a[k].astype(int) + b[k], minlength=n ** 2).reshape(n, n)  

def per_class_iu(hist):
    return np.diag(hist) / np.maximum((hist.sum(1) + hist.sum(0) - np.diag(hist)), 1) 

def per_class_PA_Recall(hist):
    return np.diag(hist) / np.maximum(hist.sum(1), 1) 

def per_class_Precision(hist):
    return np.diag(hist) / np.maximum(hist.sum(0), 1) 

def per_Accuracy(hist):
    return np.sum(np.diag(hist)) / np.maximum(np.sum(hist), 1)


def per_class_Accuracy(hist, class_idx):
    """
    Calculate accuracy for specified class
    For binary classification, class accuracy = (TP + TN) / (TP + TN + FP + FN)

    :param hist: confusion matrix
    :param class_idx: class index
    :return: accuracy for specified class
    """
    if class_idx >= hist.shape[0]:
        return 0.0

    # TP: class class_idx predicted as class_idx
    TP = hist[class_idx, class_idx]

    # TN: correctly classified pixels for all other classes
    TN = np.sum(np.diag(hist)) - TP

    # FP: pixels of other classes incorrectly predicted as class_idx
    FP = np.sum(hist[:, class_idx]) - TP

    # FN: pixels of class class_idx incorrectly predicted as other classes
    FN = np.sum(hist[class_idx, :]) - TP

    # Calculate accuracy
    accuracy = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) > 0 else 0
    return accuracy

def per_class_f1(precision, recall):
    """
    Calculate f1 score based on precision and recall
    """
    denominator = precision + recall
    f1 = np.where(denominator != 0, 2 * (precision * recall) / denominator, 0)
    return f1

def compute_mIoU(gt_dir, pred_dir, png_name_list, num_classes, name_classes=None):
    print('Num classes', num_classes)
    #-----------------------------------------#
    #   Create a matrix filled with zeros, which is a confusion matrix
    #-----------------------------------------#
    hist = np.zeros((num_classes, num_classes))

    #------------------------------------------------#
    #   Get validation set label path list for direct reading
    #   Get validation set image segmentation result path list for direct reading
    #------------------------------------------------#
    gt_imgs     = [join(gt_dir, x + ".png") for x in png_name_list]
    pred_imgs   = [join(pred_dir, x + ".png") for x in png_name_list]

    #------------------------------------------------#
    #   Read each (image-label) pair
    #------------------------------------------------#
    for ind in range(len(gt_imgs)):
        #------------------------------------------------#
        #   Read one image segmentation result and convert to numpy array
        #------------------------------------------------#
        pred = np.array(Image.open(pred_imgs[ind]))
        #------------------------------------------------#
        #   Read one corresponding label and convert to numpy array
        #------------------------------------------------#
        label = np.array(Image.open(gt_imgs[ind]))

        # If the image segmentation result and label have different sizes, skip this image
        if len(label.flatten()) != len(pred.flatten()):  
            print(
                'Skipping: len(gt) = {:d}, len(pred) = {:d}, {:s}, {:s}'.format(
                    len(label.flatten()), len(pred.flatten()), gt_imgs[ind],
                    pred_imgs[ind]))
            continue

        #------------------------------------------------#
        #   Calculate 21×21 hist matrix for one image and accumulate
        #------------------------------------------------#
        hist += fast_hist(label.flatten(), pred.flatten(), num_classes)
        # Print average mIoU for all classes after every 10 images
        if name_classes is not None and ind > 0 and ind % 10 == 0: 
            print('{:d} / {:d}: mIou-{:0.2f}%; mPA-{:0.2f}%; Accuracy-{:0.2f}%'.format(
                    ind, 
                    len(gt_imgs),
                    100 * np.nanmean(per_class_iu(hist)),
                    100 * np.nanmean(per_class_PA_Recall(hist)),
                    100 * per_Accuracy(hist)
                )
            )
    #------------------------------------------------#
    #   Calculate per-class mIoU for all validation set images
    #------------------------------------------------#
    IoUs        = per_class_iu(hist)
    PA_Recall   = per_class_PA_Recall(hist)
    Precision   = per_class_Precision(hist)
    F1 = per_class_f1(Precision, PA_Recall)
    Accuracy = per_Accuracy(hist)
    # Accuracy = per_class_Accuracy(hist, 1)
    #------------------------------------------------#
    #   Output per-class mIoU
    #------------------------------------------------#
    # if name_classes is not None:
    #     for ind_class in range(num_classes):
    #         print('===>' + name_classes[ind_class] + ':\tIou-' + str(round(IoUs[ind_class] * 100, 2)) \
    #             + '; Recall (equal to the PA)-' + str(round(PA_Recall[ind_class] * 100, 2))+ '; Precision-' + str(round(Precision[ind_class] * 100, 2)))

    # if name_classes is not None:
    #     ind_class = 1  # Only calculate class 1
    #     print('===>' + name_classes[ind_class] +
    #           ':\tIoU-' + str(round(IoUs[ind_class] * 100, 2)) +
    #           '; Recall-' + str(round(PA_Recall[ind_class] * 100, 2)) +
    #           '; Precision-' + str(round(Precision[ind_class] * 100, 2)) +
    #           '; F1-' + str(round(F1[ind_class] * 100, 2)))

    #-----------------------------------------------------------------#
    #   Calculate average mIoU across all classes for all validation images, ignoring NaN values
    #-----------------------------------------------------------------#
    # print(f"IoUs_size{IoUs.shape},PA_Recall_size{PA_Recall.shape},Precision_size{Precision.shape},F1_size{F1.shape}")
    print('===> IoU: ' + str(round(np.nanmean(IoUs[1:]) * 100, 2)) + '; Recall: ' + str(round(np.nanmean(PA_Recall[1:]) * 100, 2)) + '; Precision: ' + str(round(np.nanmean(Precision[1:]) * 100, 2)) + '; F1-: ' + str(round(np.nanmean(F1[1:]) * 100, 2))+ '; Accuracy: ' + str(round(Accuracy * 100, 2)))
    # print('===> mIoU: ' + str(round(np.nanmean(IoUs[0:]) * 100, 2)) + '; mPA: ' + str(
    #     round(np.nanmean(PA_Recall[0:]) * 100, 2)) + '; Precision: ' + str(
    #     round(np.nanmean(Precision[0:]) * 100, 2)) + '; F1-: ' + str(round(np.nanmean(F1[0:]) * 100, 2)))
    # print('===> Class 1 - IoU: ' + str(round(IoUs[1] * 100, 2)) +
    # print('===> mIoU: ' + str(round(np.nanmean(IoUs[0:]) * 100, 2)) + '; mPA: ' + str(
    #     round(np.nanmean(PA_Recall[0:]) * 100, 2)) + '; Precision: ' + str(
    #     round(np.nanmean(Precision[0:]) * 100, 2)) + '; F1-: ' + str(round(np.nanmean(F1[0:]) * 100, 2)))
    # print('===> Class 1 - IoU: ' + str(round(IoUs[1] * 100, 2)) +
    #       '; Recall: ' + str(round(PA_Recall[1] * 100, 2)) +
    #       '; Precision: ' + str(round(Precision[1] * 100, 2))+
    #           '; F1-' + str(round(F1[1] * 100, 2)))

    return np.array(hist, np.int64), IoUs[1:], PA_Recall[1:], Precision[1:], F1[1:],Accuracy
    # return np.array(hist, np.int64), IoUs[0:], PA_Recall[0:], Precision[0:], F1[0:]
    # return np.array(hist, np.int64), IoUs[1], PA_Recall[1], Precision[1], F1[1]


def adjust_axes(r, t, fig, axes):
    bb                  = t.get_window_extent(renderer=r)
    text_width_inches   = bb.width / fig.dpi
    current_fig_width   = fig.get_figwidth()
    new_fig_width       = current_fig_width + text_width_inches
    propotion           = new_fig_width / current_fig_width
    x_lim               = axes.get_xlim()
    axes.set_xlim([x_lim[0], x_lim[1] * propotion])

def draw_plot_func(values, name_classes, plot_title, x_label, output_path, tick_font_size = 12, plt_show = True):
    fig     = plt.gcf() 
    axes    = plt.gca()
    plt.barh(range(len(values)), values, color='royalblue')
    plt.title(plot_title, fontsize=tick_font_size + 2)
    plt.xlabel(x_label, fontsize=tick_font_size)
    plt.yticks(range(len(values)), name_classes, fontsize=tick_font_size)
    r = fig.canvas.get_renderer()
    for i, val in enumerate(values):
        str_val = " " + str(val) 
        if val < 1.0:
            str_val = " {0:.2f}".format(val)
        t = plt.text(val, i, str_val, color='royalblue', va='center', fontweight='bold')
        if i == (len(values)-1):
            adjust_axes(r, t, fig, axes)

    fig.tight_layout()
    fig.savefig(output_path)
    if plt_show:
        plt.show()
    plt.close()

def show_results(miou_out_path, hist, IoUs, PA_Recall, Precision, name_classes, tick_font_size = 12):
    draw_plot_func(IoUs, name_classes, "mIoU = {0:.2f}%".format(np.nanmean(IoUs)*100), "Intersection over Union", \
        os.path.join(miou_out_path, "mIoU.png"), tick_font_size = tick_font_size, plt_show = True)
    print("Save mIoU out to " + os.path.join(miou_out_path, "mIoU.png"))

    draw_plot_func(PA_Recall, name_classes, "mPA = {0:.2f}%".format(np.nanmean(PA_Recall)*100), "Pixel Accuracy", \
        os.path.join(miou_out_path, "mPA.png"), tick_font_size = tick_font_size, plt_show = False)
    print("Save mPA out to " + os.path.join(miou_out_path, "mPA.png"))
    
    draw_plot_func(PA_Recall, name_classes, "mRecall = {0:.2f}%".format(np.nanmean(PA_Recall)*100), "Recall", \
        os.path.join(miou_out_path, "Recall.png"), tick_font_size = tick_font_size, plt_show = False)
    print("Save Recall out to " + os.path.join(miou_out_path, "Recall.png"))

    draw_plot_func(Precision, name_classes, "mPrecision = {0:.2f}%".format(np.nanmean(Precision)*100), "Precision", \
        os.path.join(miou_out_path, "Precision.png"), tick_font_size = tick_font_size, plt_show = False)
    print("Save Precision out to " + os.path.join(miou_out_path, "Precision.png"))

    with open(os.path.join(miou_out_path, "confusion_matrix.csv"), 'w', newline='') as f:
        writer          = csv.writer(f)
        writer_list     = []
        writer_list.append([' '] + [str(c) for c in name_classes])
        for i in range(len(hist)):
            writer_list.append([name_classes[i]] + [str(x) for x in hist[i]])
        writer.writerows(writer_list)
    print("Save confusion_matrix out to " + os.path.join(miou_out_path, "confusion_matrix.csv"))

def generate_classification_report(all_preds, all_labels, num_classes,
                                   save_dir=None, report_name='classification_report.txt'):
    """
    Generate classification report and optionally save to file

    Parameters:
        all_preds (list of np.ndarray or np.ndarray): Model prediction results list or concatenated array
        all_labels (list of np.ndarray or np.ndarray): Ground truth labels list or concatenated array
        num_classes (int): Number of classification classes
        save_dir (str, optional): Report save path, if not provided, will not save
        report_name (str): File name, default 'classification_report.txt'

    Returns:
        report_str (str): Classification report string
    """
    # If input is a list, concatenate them
    if isinstance(all_preds, list):
        all_preds = np.concatenate([p.flatten() for p in all_preds])
    if isinstance(all_labels, list):
        all_labels = np.concatenate([l.flatten() for l in all_labels])

        # Filter out pixels with value equal to num_classes
    valid_indices = all_labels < num_classes
    filtered_preds = all_preds[valid_indices]
    filtered_labels = all_labels[valid_indices]

    # Generate classification report (only calculate valid classes 0 ~ num_classes - 1)
    report = classification_report(filtered_labels, filtered_preds, digits=4,
                                   labels=np.arange(num_classes),
                                   zero_division=0)

    # Print report
    print("\nClassification Report:")
    print(report)

    # Save report to file (if path is provided)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        report_path = os.path.join(save_dir, report_name)
        with open(report_path, 'w') as f:
            f.write("Classification Report\n")
            f.write("=====================\n")
            f.write(report)
        print(f"Classification report saved to {report_path}")

    return report
            