import os
import torch
import random
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pySankey.sankey import sankey
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score, f1_score, adjusted_mutual_info_score

plt.rcParams['font.size'] = 14


def setup_seed(seed):
    """
        Set random seeds for reproducibility across Python, NumPy, and PyTorch.

        Args:
            seed (int): The seed value to use.
    """
    torch.manual_seed(seed)           # Set seed for CPU
    torch.cuda.manual_seed(seed)      # Set seed for current GPU
    torch.cuda.manual_seed_all(seed)  # Set seed for all GPUs
    np.random.seed(seed)              # Set seed for NumPy
    random.seed(seed)                 # Set seed for Python's random module


def get_AMI(y_true, y_pred):
    """
        Calculate Adjusted Mutual Information (AMI) score.
    """
    ami = adjusted_mutual_info_score(y_true, y_pred)
    return ami


def metric_cal(pred, target_y, mapping_dict, save_dir, plt_figure=True, unknown_cal=True):
    """
        Comprehensive evaluation function for cell type annotation.

        Handles visualization (Confusion Matrix, Sankey Plot) and calculates
        various metrics (Accuracy, F1, H-score) depending on the task mode
        (Closed-set vs. Open-set).

        Args:
            pred (Tensor/Array): Predicted labels (indices).
            target_y (Tensor/Array): Ground-truth labels (indices).
            mapping_dict (dict): Dictionary mapping label indices to cell type names.
            save_dir (str): Directory to save visualization figures.
            plt_figure (bool): Whether to generate and save plots. Default: True.
            com_cal (bool): Flag to trigger specific consolidation logic (e.g., merging subtypes).
            unknown_cal (bool): If True, calculates Open-Set Recognition metrics (H-score)
                                specifically tailored for the Kidney AKI dataset.
                                If False, calculates standard classification metrics.

        Returns:
            tuple: A tuple containing various metrics depending on the mode.
    """

    # 1. Map indices back to cell type names
    target_ct = [mapping_dict.get(y.item(), None) for y in target_y]
    pred_ct = [mapping_dict.get(y.item(), None) for y in pred]

    # 2. Visualization Logic
    if plt_figure:
        # Calculate Confusion Matrix
        conf_matrix = confusion_matrix(target_ct, pred_ct)
        all_labels = np.unique(np.concatenate((target_ct, pred_ct)))

        # Plot Heatmap
        plt.figure(figsize=(8, 6))
        sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=all_labels,
                    yticklabels=all_labels,
                    cbar=False)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Labels')
        plt.ylabel('True Labels')
        plt.xticks(ticks=np.arange(len(all_labels)), labels=all_labels)
        plt.yticks(ticks=np.arange(len(all_labels)), labels=all_labels)
        plt.setp(plt.gca().get_xticklabels(), rotation=45, ha="center")
        plt.setp(plt.gca().get_yticklabels(), rotation=0, ha="right")
        plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
        # plt.show()
        plt.close()

        # Plot Sankey Diagram to visualize flow/mapping
        sankey_df = pd.DataFrame({"cell_type": target_ct, "predictions": pred_ct})
        sky = sankey(left=sankey_df["cell_type"], right=sankey_df["predictions"], aspect=30, fontsize=10)
        plt.savefig(os.path.join(save_dir, 'sankey_plot.png'), dpi=300, bbox_inches='tight')
        # plt.show()
        plt.close()

    # 3. Calculation Logic
    if not unknown_cal:
        # --- Mode A: Closed-set / General Evaluation ---
        target_ct = np.array(target_ct)
        pred_ct = np.array(pred_ct)
        classes = np.unique(target_ct)

        results = {}
        class_counts = {}

        # Calculate per-class metrics
        for cls in classes:
            true_positive = np.sum((target_ct == cls) & (pred_ct == cls))
            total_true = np.sum(target_ct == cls)
            acc = true_positive / total_true if total_true > 0 else 0
            f1 = f1_score(target_ct == cls, pred_ct == cls, zero_division=0)
            results[cls] = {'ACC': acc, 'F1': f1}
            class_counts[cls] = total_true

        results_df = pd.DataFrame(results).T
        class_acc = results_df['ACC']
        macro_acc = np.mean(results_df['ACC'])
        macro_f1 = np.mean(results_df['F1'])
        total_samples = len(target_ct)
        weighted_acc = np.sum([results[cls]['ACC'] * class_counts[cls] for cls in classes]) / total_samples
        weighted_f1 = f1_score(target_ct, pred_ct, average='weighted', zero_division=0)

        return class_acc, macro_acc, macro_f1, weighted_acc, weighted_f1
    else:
        # --- Mode B: Open-Set Recognition Evaluation (Specific to Kidney Data) ---
        # Hardcoded class definitions for the AKI Kidney experiment
        known_classes = [ct for ct in np.unique(target_ct) if ct != 'Unknown']

        # 1. Calculate Known Accuracy (Per Class)
        known_acc_per_class = []
        for cls in known_classes:
            mask = np.array(target_ct) == cls
            if np.sum(mask) > 0:
                acc = accuracy_score(np.array(target_ct)[mask], np.array(pred_ct)[mask])
                known_acc_per_class.append(acc)
        known_acc_class = np.mean(known_acc_per_class)  # Macro-average for known classes

        # 2. Calculate Known Accuracy (Total / Micro-average)
        known_mask = np.isin(target_ct, known_classes)
        known_acc_total = accuracy_score(np.array(target_ct)[known_mask], np.array(pred_ct)[known_mask])

        # Calculate unknown ACC
        unknown_mask = np.array(target_ct) == 'Unknown'
        if len(np.where(unknown_mask == True)[0]) != 0:
            unknown_mask1 = np.array(pred_ct) == 'Unknown'
            unknown_acc = np.sum(unknown_mask & unknown_mask1) / np.sum(unknown_mask)
        else:
            unknown_acc = 0

        # 4. Calculate H-score (Harmonic Mean of Known and Unknown Accuracy)
        h_score = 2 * (known_acc_total * unknown_acc) / (known_acc_total + unknown_acc)
        h_score1 = 2 * (known_acc_class * unknown_acc) / (known_acc_class + unknown_acc)

        return known_acc_per_class, known_acc_class, known_acc_total, unknown_acc, h_score, h_score1