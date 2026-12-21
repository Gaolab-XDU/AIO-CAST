import os
import copy
import model
import torch
import datetime
import matplotlib
import numpy as np
import pandas as pd
import scanpy as sc
import torch.nn as nn
import scipy.sparse as sp
from itertools import cycle
import torch.optim as optim
import matplotlib.pyplot as plt
import torch.nn.functional as F
from utils import metric_cal, get_AMI
from torch.utils.data import DataLoader
from preprocess import generate_dataloaders
from loss import AIO_loss, LabelSmoothingCrossEntropy

matplotlib.use('Agg')
plt.rcParams['font.size'] = 14


class AIO_CAST:
    """
        Implementation of the AIO-CAST framework for single-cell spatial transcriptomics annotation.

        This class handles model initialization, training loops, evaluation, and prediction.
    """
    def __init__(self, args, common_data, save_dir):
        """
            Initialize the AIO_CAST model.

            Args:
                args (Namespace): Configuration arguments containing hyperparameters.
                common_data (AnnData): Preprocessed AnnData object containing both Reference and Target data.
                save_dir (str): Directory path for saving models and logs.
        """
        self.args = args
        self.common_data = common_data
        self.save_dir = save_dir

        args.input_dim = common_data.X.shape[-1]
        args.out_dim = common_data.X.shape[-1]

        self.AE = model.AutoEncoder(input_dim=args.input_dim,
                                    hidden_dims=args.hidden_dims,
                                    latent_dim=args.latent_dim,
                                    activation=args.hidden_act
                                    ).to(args.device)

        self.mlp = model.mlp(in_dim=args.latent_dim,
                             hidden_mlp=args.hidden_mlp,
                             feat_dim=args.latent_dim
                             ).to(args.device)

        self.classifier = model.ResClassifier_MME_L2(input_size=args.latent_dim,
                                                     hidden_dim=args.cls_dim,
                                                     num_classes=2 * args.n_cls,
                                                     temp=0.05,
                                                     norm=True
                                                     ).to(args.device)

        self.optimizer = optim.Adam(list(self.AE.parameters())
                                    + list(self.mlp.parameters())
                                    + list(self.classifier.parameters()),
                                    lr=args.lr,
                                    weight_decay=args.wd)

        self.ami_max = 0
        self._cur_epoch_best = 0
        self.best_state_dict = None
        self.best_ami = 0
        self._cur_epoch = 0

    def save_model_weights(self):
        """
            Save deep copies of the current model weights to memory.
        """
        self.best_state_dict = {
            'AE': copy.deepcopy(self.AE.state_dict()),
            'mlp': copy.deepcopy(self.mlp.state_dict()),
            'classifier': copy.deepcopy(self.classifier.state_dict())
        }

    def _decide_checkpoint_backup(self, train_f1, ami, n_pass, eps=1e-4, backup_stride=1000):
        """
            Determine whether to save the current model checkpoint based on performance metrics.

            Args:
                train_f1 (float): Current training F1 score.
                ami (float): Current Adjusted Mutual Information score.
                n_pass (int): Minimum epoch threshold before saving best models.
                eps (float): Epsilon for AMI improvement comparison.
                backup_stride (int): Interval for periodic backups.

            Returns:
                bool: True if a backup was performed, False otherwise.
        """
        backup = False
        # Save best model if performance improves and training is stable
        if (self._cur_epoch >= n_pass - 1) and (train_f1 > self.args.best_f1_thre):
            if ami > self.ami_max + eps:
                self.ami_max = ami
                self._cur_epoch_best = self._cur_epoch
                self.best_ami = ami
                self.save_model_weights()
                backup = True
                print(f'[new best] model weights backup (AMI: {ami:.4f}, epoch: {self._cur_epoch})')

            # Periodic backup
            elif self._cur_epoch > 0 and self._cur_epoch % backup_stride == 0:
                self.save_model_weights()
                backup = True
                print(f'[periodic backup] model weights backup (epoch: {self._cur_epoch})')

        return backup

    def train_epoch(self, args, sc_dataloader, st_dataloader, class_weights):
        """
            Execute one training epoch.

            Args:
                args: Arguments.
                sc_dataloader: DataLoader for labeled (source/reference) data.
                st_dataloader: DataLoader for unlabeled (target/spatial) data.
                class_weights: Tensor containing class weights for handling imbalance.

            Returns:
                tuple: Average losses (total, cross-entropy, reconstruction, AIO-loss).
        """
        self.AE.train()
        self.mlp.train()
        self.classifier.train()

        # Define loss functions
        ce_loss = LabelSmoothingCrossEntropy(eps=args.smooth_eps, class_weights=class_weights)
        Recon_Loss = nn.MSELoss()

        sum_loss = 0
        sum_s = 0
        sum_open = 0
        sum_recon = 0

        # Zip dataloaders, cycling the shorter one to match the longer one
        if len(sc_dataloader) > len(st_dataloader):
            iters = zip(sc_dataloader, cycle(st_dataloader))
        else:
            iters = zip(cycle(sc_dataloader), st_dataloader)

        for batch_idx, ((x_labeled, y_labeled, id_labeled), (x_unlabeled, _, _)) in enumerate(iters):
            x_labeled = x_labeled.to(args.device)
            x_unlabeled = x_unlabeled.to(args.device)
            y_labeled = y_labeled.to(args.device)

            self.optimizer.zero_grad()
            self.classifier.weight_norm()

            encoded_l, decoded_l = self.AE(x_labeled)
            encoded_u, decoded_u = self.AE(x_unlabeled)

            out_l = self.mlp(encoded_l)
            out_u = self.mlp(encoded_u)

            out_labeled_open = self.classifier(out_l)
            out_unlabeled_open = self.classifier(out_u)

            out_open = torch.cat((out_labeled_open, out_unlabeled_open), dim=0)

            recon_loss = Recon_Loss(decoded_l, x_labeled) + Recon_Loss(decoded_u, x_unlabeled)

            out_labeled_s = out_labeled_open.reshape(x_labeled.shape[0], 2, -1)[:, 1, :]
            loss_s = ce_loss(out_labeled_s, y_labeled.long())

            out_open_top_k = out_open
            tensor_none = torch.full((len(x_unlabeled),), fill_value=float('nan')).to(args.device)
            label_s_top_k = torch.cat([y_labeled, tensor_none], dim=0)
            out_open_top_k = F.softmax(out_open_top_k.reshape(out_open_top_k.shape[0], -1), 1)
            out_open_top_k = out_open_top_k.view(out_open_top_k.size(0), 2, -1)

            unlabeled_weights = torch.ones(out_open.size(0)).cuda()
            unlabeled_indices = len(out_labeled_open) + torch.arange(0, out_unlabeled_open.size(0))
            unlabeled_weights[unlabeled_indices] = args.unlabeled_weights

            open_loss_pos, open_loss_neg, loss_connection_first = AIO_loss(out_open_top_k,
                                                                           label_s_top_k,
                                                                           unlabeled_weights)
            loss_open = (open_loss_pos + open_loss_neg + loss_connection_first) / 3

            loss = loss_s + loss_open + recon_loss

            loss.backward()
            self.optimizer.step()

            sum_loss += loss.item()
            sum_open += loss_open.item()
            sum_s += loss_s.item()
            sum_recon += recon_loss.item()

        return (sum_loss / (batch_idx + 1),
                sum_s / (batch_idx + 1),
                sum_recon / (batch_idx + 1),
                sum_open / (batch_idx + 1))

    def pred(self, st_dataset, use_best_model=True):
        """
            Perform inference on the target dataset.

            Args:
                st_dataset (Dataset): Target dataset.
                use_best_model (bool): If True, load the best saved weights.
                                       If False, use current model weights.

            Returns:
                tuple: (predictions numpy array, raw probability tensor)
                        Predictions are class indices, with -1 representing 'Unknown'.
        """
        # Load best weights if requested and available
        if use_best_model and self.best_state_dict is not None:
            self.AE.load_state_dict(self.best_state_dict['AE'])
            self.mlp.load_state_dict(self.best_state_dict['mlp'])
            self.classifier.load_state_dict(self.best_state_dict['classifier'])

        self.AE.eval()
        self.mlp.eval()
        self.classifier.eval()

        st_dataloader = DataLoader(st_dataset, batch_size=len(st_dataset), shuffle=False)

        with torch.no_grad():
            for batch_idx, (x_unlabeled, y_unlabeled, _) in enumerate(st_dataloader):
                x_unlabeled = x_unlabeled.to(self.args.device)

                encoded_x, _ = self.AE(x_unlabeled)
                out_x = self.mlp(encoded_x)
                out_open = self.classifier(out_x)

                out_open = F.softmax(out_open, 1)

                out = out_open.view(x_unlabeled.shape[0], 2, -1)[:, 1, :]
                pred = out.data.max(1)[1]

                out_open = out_open.view(x_unlabeled.shape[0], 2, -1)
                ind_unk = torch.tensor(np.where(np.max(out_open.data.cpu().numpy()[:, 0, :], axis=1) >=
                                                np.max(out_open.data.cpu().numpy()[:, 1, :], axis=1))[0])
                pred[ind_unk] = -1

        return pred.cpu().numpy(), out_open

    def train(self):
        """
            Main training pipeline.

            Handles data loading, clustering (if needed), training loop,
            metric logging, visualization, and result saving.
        """
        # 1. Data Preparation
        (sc_common, st_common, sc_label, st_label,
         sc_dataset, st_dataset, sc_dataloader, st_dataloader) = generate_dataloaders(self.common_data,
                                                                                      batch_size=self.args.batch_size)

        # 2. Pre-compute Clusters for AMI calculation (if not present)
        if 'leiden' in st_common.obs:
            st_cluster_labels = st_common.obs['leiden'].astype(int).values
            print("Using precomputed Leiden clusters.")
        else:
            print("Performing Leiden clustering for AMI calculation...")
            sc.pp.pca(st_common, n_comps=30)
            sc.pp.neighbors(st_common, use_rep='X_pca', n_pcs=30, n_neighbors=20)
            sc.tl.leiden(st_common, resolution=0.4)
            st_cluster_labels = st_common.obs['leiden'].astype(int).values

        # 3. Class Weight Calculation
        class_counts = torch.bincount(torch.from_numpy(sc_label), minlength=len(np.unique(sc_label)))
        class_weights = len(sc_label) / (len(np.unique(sc_label)) * class_counts).float().to(self.args.device)

        # 4. Mapping Dictionary Construction
        mapping_dict1 = pd.Series(st_common.obs['cell_type'].values, index=st_common.obs['labels']).to_dict()
        mapping_dict2 = pd.Series(sc_common.obs['cell_type'].values, index=sc_common.obs['labels']).to_dict()
        mapping_dict = {**mapping_dict1, **mapping_dict2}
        mapping_dict[-1] = 'Unknown'

        # 5. Initialize Logging
        log_data = []

        # 6. Training Loop
        for epoch in range(self.args.epochs):
            self._cur_epoch = epoch
            current_time = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')

            # Train
            sum_loss, sum_s, sum_recon, sum_open = self.train_epoch(self.args, sc_dataloader,
                                                                    st_dataloader, class_weights)

            # Evaluate on Training Data (Labeled)
            train_pred, _ = self.pred(sc_dataset, use_best_model=False)

            # Metric Calculation
            (_, train_macro_acc, train_macro_f1,
             weighted_train_acc, weighted_train_f1) = metric_cal(train_pred,
                                                                 sc_label,
                                                                 mapping_dict,
                                                                 self.save_dir,
                                                                 plt_figure=False,
                                                                 unknown_cal=False)

            # Calculate AMI (after warmup)
            current_ami = 0.0
            if epoch >= 10:
                test_pred, _ = self.pred(st_dataset, use_best_model=False)
                current_ami = get_AMI(st_cluster_labels, test_pred)

                self._decide_checkpoint_backup(weighted_train_f1, current_ami, 10, eps=self.args.eps)

            # Logging Logic
            epoch_log = {'epoch': epoch,
                         'total_loss': sum_loss,
                         'sum_s': sum_s,
                         'sum_recon': sum_recon,
                         'sum_open': sum_open,
                         'AMI': current_ami,
                         'train_macro_f1': train_macro_f1,
                         'train_macro_acc': train_macro_acc,
                         'train_weighted_f1': weighted_train_f1,
                         'train_weighted_acc': weighted_train_acc
                         }
            log_data.append(epoch_log)

            # Print Progress
            print(f"Epoch [{epoch}] Time: {current_time} Loss: {sum_loss:.6f} AMI: {current_ami:.4f}")
            print(f"Train W-F1: {weighted_train_f1:.6f}")

        # 7. Post-Training: Save Logs and Plots
        df = pd.DataFrame(log_data)
        df.to_csv(os.path.join(self.save_dir, 'loss.csv'), index=False)
        self._plot_training_curves(df)

        # 8. Final Inference with Best Model
        self._finalize_inference(st_dataset, st_label, mapping_dict)

    def _plot_training_curves(self, df):
        """Plot training curves."""
        metrics = ['total_loss', 'sum_s', 'sum_recon', 'sum_open', 'AMI', 'train_macro_f1',
                   'train_macro_acc', 'train_weighted_f1', 'train_weighted_acc']
        for metric in metrics:
            plt.figure()
            plt.plot(df['epoch'], df[metric], label=metric)
            plt.legend()
            plt.title(metric)
            plt.savefig(os.path.join(self.save_dir, f'{metric}.png'), dpi=300, bbox_inches='tight')
            plt.close()

    def _finalize_inference(self, st_dataset, st_label, mapping_dict):
        """
            Final inference pipeline: Load best model, generate embeddings/predictions,
            save results, and report final evaluation metrics.

            Args:
                st_dataset (Dataset): The target (spatial) dataset for inference.
                st_label (array-like): Ground truth labels for the target dataset.
                mapping_dict (dict): Dictionary mapping label indices to cell type names.
        """
        # 1. Load the best model weights if available
        # Ensures that final evaluation is based on the best performing epoch
        if self.best_state_dict is not None:
            print(f"Loading best model from epoch {self._cur_epoch_best} with AMI {self.best_ami:.4f}")
            self.AE.load_state_dict(self.best_state_dict['AE'])
            self.mlp.load_state_dict(self.best_state_dict['mlp'])
            self.classifier.load_state_dict(self.best_state_dict['classifier'])

        # Set models to evaluation mode
        self.AE.eval()
        self.mlp.eval()
        self.classifier.eval()

        # 2. Extract latent embeddings for the target dataset
        st_dataloader = DataLoader(st_dataset, batch_size=len(st_dataset), num_workers=4, shuffle=False)
        emb_u = []
        y_u = []

        with torch.no_grad():
            for batch_idx, (x_unlabeled, y_unlabeled, _) in enumerate(st_dataloader):
                x_unlabeled = x_unlabeled.to(self.args.device)
                y_unlabeled = y_unlabeled.to(self.args.device)

                # Get embeddings from AutoEncoder
                encoded_u, _ = self.AE(x_unlabeled)
                emb_u.append(encoded_u)
                y_u.append(y_unlabeled)

        # Concatenate batches
        emb_u = torch.cat(emb_u, dim=0)
        y_u = torch.cat(y_u, dim=0)

        # 3. Create and Save AnnData object
        adata_u = sc.AnnData(sp.csr_matrix(emb_u.cpu().numpy()), dtype=np.float32)
        adata_u.obs['cell_type'] = [mapping_dict.get(y.item(), None) for y in y_u]
        adata_u.obs['source'] = 'ST'
        adata_u.obs['domain_id'] = 0

        # Perform prediction
        pred, out_open = self.pred(st_dataset, use_best_model=True)
        adata_u.obs['pred'] = [mapping_dict.get(y.item(), None) for y in pred]

        # Save the AnnData object
        adata_u.write_h5ad(os.path.join(self.save_dir, 'adata_u.h5ad'))

        # 4. Calculate Final Metrics
        (per_class_acc, macro_acc, macro_f1,
         weighted_acc, weighted_f1) = metric_cal(pred,
                                                 st_label,
                                                 mapping_dict,
                                                 self.save_dir,
                                                 plt_figure=True,
                                                 unknown_cal=False
                                                 )

        print('--- Final Evaluation Results ---')
        print('Acc of known classes & unknown class: ')
        print(" ".join(format(x, ".6f") for x in per_class_acc))
        print('Macro_ACC:', format(macro_acc, '.6f'))
        print('Macro-F1: ', format(macro_f1, '.6f'))
        print('Weighted-F1: ', format(weighted_f1, '.6f'))
        print('Weighted ACC: ', format(weighted_acc, '.6f'))

        save_path = os.path.join(self.save_dir, "evaluation_metrics.txt")
        with open(save_path, 'w') as f:
            f.write('acc of known classes & unknown class: \n')
            f.write(" ".join(format(x, ".6f") for x in per_class_acc) + '\n')
            f.write(f'macro_acc: {format(macro_acc, ".6f")}\n')
            f.write(f'macro_f1: {format(macro_f1, ".6f")}\n')
            f.write(f'weighted_f1: {format(weighted_f1, ".6f")}\n')
            f.write(f'weighted ACC: {format(weighted_acc, ".6f")}\n')

        if self.args.unknown_val:
            # 5. Calculate Final Metrics (Unknown Detection - Optional)
            # If unknown validation is enabled, calculate H-scores and unknown accuracy
            (_, known_acc_class, known_acc_total,
             unknown_acc, h_score, h_score1) = metric_cal(pred,
                                                          st_label,
                                                          mapping_dict,
                                                          self.save_dir,
                                                          plt_figure=True,
                                                          unknown_cal=True
                                                         )

            print('Known_ACC (per class):', format(known_acc_class, '.6f'))
            print('Known_ACC (total): ', format(known_acc_total, '.6f'))
            print('Unknown_ACC: ', format(unknown_acc, '.6f'))
            print('H-score: ', format(h_score, '.6f'))
            print('H-score1: ', format(h_score1, '.6f'))

            save_path1 = os.path.join(self.save_dir, "evaluation_metrics_unknown.txt")
            with open(save_path1, 'w') as f1:
                f1.write(f'known_acc (per class): {format(known_acc_class, ".6f")}\n')
                f1.write(f'known_acc (total): {format(known_acc_total, ".6f")}\n')
                f1.write(f'unknown_acc: {format(unknown_acc, ".6f")}\n')
                f1.write(f'h_score: {format(h_score, ".6f")}\n')
                f1.write(f'h_score1: {format(h_score1, ".6f")}\n')