import torch
import torch.nn as nn
import torch.nn.functional as F


def AIO_loss(out_open, label, weights, lambada=1.5):
    """
        Calculate the AIO Loss for high-resolution cell type annotation.

        This loss function is adapted from the 'ova_loss_amlp' proposed by Zang et al. (ICCV 2023),
        extended to handle unlabeled target data alongside labeled reference data.

        Reference:
        Zang, Zelin, et al. "Boosting novel category discovery over domains with soft contrastive
        learning and all in one classifier." Proceedings of the IEEE/CVF International Conference
        on Computer Vision. 2023.

        Args:
            out_open (Tensor): Output from the AIO classifier with shape [Batch, 2, Num_Classes].
                               [:, 1, :] represents probability of belonging to class k (P_k).
                               [:, 0, :] represents probability of NOT belonging to class k (Not_P_k).
            label (Tensor): Ground-truth labels. Unlabeled data (Target) should be denoted by NaN.
            weights (Tensor): Weights for samples to balance the open_loss_neg contribution.
            lambada (float): Weighting coefficient for the connection loss term, its value is set according to
                             Zang et al. (ICCV 2023).

        Returns:
            tuple: (open_loss_pos, open_loss_neg, loss_connection_first)
    """
    assert len(out_open.size()) == 3
    assert out_open.size(1) == 2

    # --- 1. Prepare Masks and Labels ---
    # Create a mask to distinguish between Labeled (Reference) and Unlabeled (Target) data
    labeled_mask = ~torch.isnan(label)

    # Initialize positive label matrix (one-hot like)
    # Shape: [Batch, Num_Classes]
    label_p = torch.zeros((out_open.size(0), out_open.size(2))).long().cuda()
    label_range = torch.arange(0, out_open.size(0)).long().cuda()
    # Cast label to long for indexing
    # Note: NaNs in 'label' will be cast to garbage values, but masked out later using labeled_mask
    label = label.long()

    # Assign 1s only for labeled samples at their ground truth class indices
    if labeled_mask.any():
        label_p[label_range[labeled_mask], label[labeled_mask]] = 1

    # label_n (Negative Labels): 1 if the sample does NOT belong to class k
    # For labeled data: 1 everywhere except the true class.
    # For unlabeled data: 1 everywhere (enforcing "not belonging" to any known class).
    label_n = 1 - label_p

    # --- 2. Calculate Positive Loss (open_loss_pos) ---
    # Objective: Maximize P(x belongs to class k) for the true class k.
    # Applied ONLY to Labeled Data.
    if labeled_mask.any():
        open_loss_pos = torch.mean(
            torch.sum(-torch.log(out_open[labeled_mask, 1, :] + 1e-8) * label_p[labeled_mask], 1))
    else:
        open_loss_pos = torch.tensor(0.0).cuda()

    # --- 3. Calculate Negative Loss (open_loss_neg) ---
    # Objective: Maximize P(x does NOT belong to class j).
    # Applied to BOTH Labeled (for j != true class) and Unlabeled Data (for all j).
    if weights is not None:
        # Calculate loss vector for all samples first
        # We take the max across classes to penalize the most confusing class
        loss_vec = torch.max(-torch.log(out_open[:, 0, :] + 1e-8) * label_n, 1)[0]

        # Separate indices
        labeled_indices = torch.where(labeled_mask)[0]
        unlabeled_indices = torch.where(~labeled_mask)[0]

        labeled_loss = torch.tensor(0.0).cuda()
        unlabeled_loss = torch.tensor(0.0).cuda()

        # Compute loss for labeled samples
        if len(labeled_indices) > 0:
            # Note: Weights might be applied here if class balancing is needed for reference
            labeled_loss_vec = loss_vec[labeled_indices] * weights[labeled_indices]
            labeled_loss = torch.sum(labeled_loss_vec)  # / len(labeled_indices)

        # Compute loss for unlabeled samples
        if len(unlabeled_indices) > 0:
            unlabeled_loss_vec = loss_vec[unlabeled_indices] * weights[unlabeled_indices]
            unlabeled_loss = torch.sum(unlabeled_loss_vec)  # / len(unlabeled_indices)

        if torch.sum(weights[unlabeled_indices]) > 0:
            # Combine losses
            open_loss_neg = (labeled_loss + unlabeled_loss) / (len(labeled_indices) + len(unlabeled_indices))
        else:
            open_loss_neg = labeled_loss / len(labeled_indices)

    else:
        loss_vec = torch.max(-torch.log(out_open[:, 0, :] + 1e-8) * label_n, 1)[0]
        open_loss_neg = torch.mean(loss_vec) * 1

    # --- 4. Calculate Connection Loss (loss_connection_first) ---
    # Objective: Maximize the gap between the probability of the most likely class and the probability of
    # the most likely "non-class".
    # Applied ONLY to Labeled Data to enforce clear decision boundaries for known types.
    known_p_first = torch.max(out_open[:, 1, :], dim=1)[0]    # Max probability of belonging
    unknown_p_first = torch.max(out_open[:, 0, :], dim=1)[0]  # Max probability of NOT belonging

    if labeled_mask.any():
        diff = known_p_first[labeled_mask] - unknown_p_first[labeled_mask]
        # Encourages diff to be large (positive)
        loss_connection_first = torch.mean(-torch.log(diff.abs() + 1e-8) * torch.sign(diff)) * lambada
    else:
        loss_connection_first = torch.tensor(0.0).cuda()

    return open_loss_pos, open_loss_neg, loss_connection_first


class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, eps=0.1, class_weights=None, reduction='mean'):
        """
            Weighted Cross-Entropy with Label Smoothing.

            Reference:
            Xingyan Liu, Qunlun Shen, and Shihua Zhang. "Cross-species cell-type assignment
            from single-cell RNA-seq data by a heterogeneous graph neural network."
            Genome Research 33.1 (2023): 96-111.
        """
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.eps = eps
        self.class_weights = class_weights
        self.reduction = reduction

    def forward(self, output, target):
        num_classes = output.size(-1)
        log_preds = F.log_softmax(output, dim=-1)

        ce_loss = F.nll_loss(log_preds, target, weight=self.class_weights, reduction=self.reduction)

        smooth_loss = -log_preds.sum(dim=-1).mean() / num_classes

        return (1 - self.eps) * ce_loss + self.eps * smooth_loss

