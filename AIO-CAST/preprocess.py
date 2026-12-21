import os
import numpy as np
import pandas as pd
import scanpy as sc
from collections import Counter
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from down_sampling import downsample_total_counts, downsample_counts_per_cell, simulate_dropout


def data_preprocess(sc_data, st_data, save_dir, st_label=False, robustness_setting=False,
                    downsample_strategy='downsample_total_counts', downsample_param=0.8):
    """
        Preprocess single-cell (Reference) and spatial transcriptomics (Target) datasets.

        This function handles:
        1. Downsampling/Simulate_dropout of the target dataset.
        2. Merging datasets and aligning cell type labels.
        3. Normalization and Log-transformation.
        4. Feature selection (HVGs & DEGs) to preserve biological variance from both domains.

        Args:
            sc_data (AnnData): Reference single-cell RNA-seq data (labeled).
            st_data (AnnData): Target spatial transcriptomics data (usually unlabeled).
            save_dir (str): Directory to save selected features.
            st_label (bool): If True, treats ST data as labeled (for validation).
                             If False, masks ST labels (for inference/training).
            robustness_setting (bool): If True, loads pre-calculated features (Inference mode).
                                       If False, calculates features from scratch (Training mode).
            downsample_strategy (str): Strategy to mimic sparsity ('downsample_total_counts', etc.).
            downsample_param (float): Parameter for the downsampling strategy.

        Returns:
            AnnData: The processed and concatenated AnnData object containing common features.
    """

    # 1. Downsampling / Simulate_dropout on Spatial Data
    if downsample_strategy is not None:
        if downsample_strategy == 'downsample_total_counts':
            st_data = downsample_total_counts(st_data, frac=downsample_param, copy=True)
        elif downsample_strategy == 'downsample_counts_per_cell':
            st_data = downsample_counts_per_cell(st_data, frac=downsample_param, copy=True)
        elif downsample_strategy == 'simulate_dropout':
            st_data = simulate_dropout(st_data, dropout_rate=downsample_param)

    # 2. Concatenate datasets (Inner join on genes)
    # 'domain_id' will differentiate sources: '0' -> st_data, '1' -> sc_data
    common_data = st_data.concatenate(sc_data, join="inner", batch_key="domain_id")

    # 3. Label Alignment and Encoding
    if st_label:
        # --- Scenario A: Both datasets are labeled (Validation/Benchmarking) ---
        labels = np.zeros(len(common_data))

        # Identify overlapping and specific cell types
        sc_types = np.unique(sc_data.obs["cell_type"])
        st_types = np.unique(st_data.obs["cell_type"])

        common_cell_type = [i for i in sc_types if i in st_types]
        sc_specific_celltype = [i for i in sc_types if i not in st_types]
        novel_cell_type = [i for i in st_types if i not in sc_types]

        # Assign integer IDs to each group sequentially
        type_nums_common = np.arange(len(common_cell_type))
        type_nums_sc_specific = np.arange(len(sc_specific_celltype)) + len(common_cell_type)
        type_nums_novel = np.arange(len(novel_cell_type)) + len(common_cell_type) + len(sc_specific_celltype)

        common_data.obs["label"] = common_data.obs["cell_type"]

        # Map string cell types to integer labels
        for i in range(len(common_cell_type)):
            labels[common_data.obs["label"] == common_cell_type[i]] = type_nums_common[i]
        for i in range(len(sc_specific_celltype)):
            labels[common_data.obs["label"] == sc_specific_celltype[i]] = type_nums_sc_specific[i]
        for i in range(len(novel_cell_type)):
            labels[common_data.obs["label"] == novel_cell_type[i]] = type_nums_novel[i]

        labels = np.asarray(labels, dtype=int)
        common_data.obs["labels"] = labels

        sc_labels = labels[common_data.obs["domain_id"] == "1"]
        st_labels = labels[common_data.obs["domain_id"] == "0"]

        sc_data.obs["labels"] = pd.Categorical(sc_labels, categories=np.unique(sc_labels))
        st_data.obs["labels"] = pd.Categorical(st_labels, categories=np.unique(st_labels))

        print("cell types in labeled reference dataset:", np.unique(sc_labels))
        print("cell types in unlabeled target dataset:", np.unique(st_labels))
    else:
        # --- Scenario B: Target is unlabeled (Training/Inference) ---
        labels = np.zeros(len(common_data))
        cell_types = np.unique(sc_data.obs["cell_type"])
        type_nums = np.arange(len(cell_types))

        common_data.obs["label"] = common_data.obs["cell_type"]

        # Map reference types
        for i in range(len(cell_types)):
            labels[common_data.obs["label"] == cell_types[i]] = type_nums[i]

        labels = np.asarray(labels, dtype=int)
        common_data.obs["labels"] = labels

        common_data.obs.loc[common_data.obs["domain_id"] == "0", "labels"] = -1

        sc_labels = labels[common_data.obs["domain_id"] == "1"]
        sc_data.obs["labels"] = pd.Categorical(sc_labels, categories=np.unique(sc_labels))
        st_data.obs["labels"] = -1

        print("cell types in labeled reference dataset:", np.unique(sc_labels))

    # 4. Normalization
    sc.pp.normalize_total(common_data)
    sc.pp.log1p(common_data)

    # 5. Feature Selection (HVGs + DEGs)
    if robustness_setting is False:
        # --- Calculate features ---
        if len(common_data.var.index) > 2000:
            st_common = common_data[common_data.obs['domain_id'] == '0']
            sc_common = common_data[common_data.obs['domain_id'] == '1']

            # A. Highly Variable Genes (HVGs) for both domains
            print("Selecting HVGs...")
            sc.pp.highly_variable_genes(st_common, n_top_genes=2000)
            st_common_hvgs = st_common.var[st_common.var['highly_variable']].index

            sc.pp.highly_variable_genes(sc_common, n_top_genes=2000)
            sc_common_hvgs = sc_common.var[sc_common.var['highly_variable']].index

            # B. DEGs for Reference (Supervised)
            print("Selecting scRNA DEGs by cell type...")
            sc.tl.rank_genes_groups(sc_common, groupby='cell_type', method='t-test')
            sc_common_degs = set()
            for cell_type in np.unique(sc_common.obs['cell_type']):
                top_genes = sc.get.rank_genes_groups_df(sc_common, group=cell_type).head(50)['names']
                sc_common_degs.update(top_genes)

            # C. DEGs for Target (Unsupervised via Clustering)
            # We cluster ST data first to find structure, then select genes defining that structure.
            print("Performing Leiden clustering on ST data for feature selection...")
            sc.pp.pca(st_common, n_comps=30)
            sc.pp.neighbors(st_common, use_rep='X_pca', n_pcs=30, n_neighbors=20)
            sc.tl.leiden(st_common, resolution=0.4)

            print("Selecting ST DEGs by Leiden clusters...")
            sc.tl.rank_genes_groups(st_common, groupby='leiden', method='t-test')
            st_common_degs = set()
            for cluster in np.unique(st_common.obs['leiden']):
                top_genes = sc.get.rank_genes_groups_df(st_common, group=cluster).head(50)['names']
                st_common_degs.update(top_genes)

            # D. Union of all important features
            final_features = set(sc_common_hvgs).union(sc_common_degs).union(set(st_common_hvgs)).union(st_common_degs)
            final_features = sorted(final_features)
            print(f"Final selected features: {len(final_features)}")

            # Save features for inference
            df_features = pd.DataFrame({"gene": final_features})
            df_features.to_csv(os.path.join(save_dir, 'final_features.csv'), index=False)

            # Subset data
            common_data = common_data[:, list(final_features)]
            print(len(common_data.var.index))

            if not pd.api.types.is_categorical_dtype(st_common.obs['leiden']):
                st_common.obs['leiden'] = st_common.obs['leiden'].astype('category')

            if -1 not in st_common.obs['leiden'].cat.categories:
                st_common.obs['leiden'] = st_common.obs['leiden'].cat.add_categories([-1])

            common_data.obs['leiden'] = st_common.obs['leiden'].reindex(common_data.obs.index, fill_value=-1)

    else:
        # --- Load pre-calculated features ---
        df_features = pd.read_csv(os.path.join(save_dir, 'final_features.csv'))
        final_features = df_features['gene'].values
        common_data = common_data[:, list(final_features)]
        print(f"Loaded {len(common_data.var.index)} features from file.")

    print("Common genes in the dataset:", len(common_data.var.index))
    return common_data


class SingleCellDataset(Dataset):
    def __init__(self, data, labels):
        """
            Args:
                data (sparse matrix): Gene expression matrix (cells x genes).
                labels (array-like): Integer labels for cell types.
        """
        self.data = data
        self.labels = labels
        self.shape = data.shape

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        x = self.data[idx].toarray().squeeze()
        labels = self.labels[idx].squeeze()

        return x, labels, idx


def generate_dataloaders(common_data, batch_size=256):
    """
        Generate DataLoaders for Reference (sc) and Target (st) datasets.

        Implements specific strategies for:
        1. Class Imbalance: Uses WeightedRandomSampler for the reference dataset.
        2. Small Reference Data: Adjusts batching strategy if reference is much smaller than target.
    """
    sc_common = common_data[common_data.obs["domain_id"] == "1"]
    st_common = common_data[common_data.obs["domain_id"] == "0"]

    sc_label = np.array(sc_common.obs["labels"])
    st_label = np.array(st_common.obs["labels"])

    sc_dataset = SingleCellDataset(sc_common.X, sc_label)
    st_dataset = SingleCellDataset(st_common.X, st_label)

    sc_size = len(sc_dataset)
    st_size = len(st_dataset)

    # Strategy 1: Handling Small Reference Datasets
    # If sc_data is small relative to st_data, use full-batch or large-batch for sc
    if batch_size is not None:
        if sc_size < st_size and sc_size < 40000 and (sc_size / st_size) < 0.5:
            sc_batch_size = sc_size
            st_batch_size = min(batch_size, st_size)
            print("Strategy: sc_data does not divide minibatch (Full Batch), st_data divides minibatch\n")
            print(f"Batch sizes - SC: {sc_batch_size}, ST: {st_batch_size}\n")

            sc_dataloader = DataLoader(
                dataset=sc_dataset, batch_size=sc_batch_size, shuffle=False, num_workers=4, drop_last=False)
            st_dataloader = DataLoader(dataset=st_dataset, batch_size=st_batch_size, shuffle=True, num_workers=4,
                                       drop_last=False)

        # Strategy 2: Standard Mini-batch Training with Class Balancing
        else:
            sc_batch_size = min(batch_size, sc_size)
            st_batch_size = min(batch_size, st_size)
            print("Strategy: Standard Mini-batch training\n")
            print(f"Batch sizes - SC: {sc_batch_size}, ST: {st_batch_size}\n")

            classes = sc_label
            freq = Counter(classes)
            class_weight = {x: 1.0 / freq[x] for x in freq}
            source_weights = [class_weight[x] for x in classes]

            sampler = WeightedRandomSampler(source_weights, len(sc_dataset.labels))

            sc_dataloader = DataLoader(dataset=sc_dataset, batch_size=sc_batch_size, sampler=sampler,
                                       num_workers=4, drop_last=True)
            st_dataloader = DataLoader(dataset=st_dataset, batch_size=st_batch_size, shuffle=True, num_workers=4,
                                       drop_last=False)

    # Strategy 3: Full Batch (if batch_size is None)
    else:
        sc_batch_size = sc_size
        st_batch_size = st_size
        print("Strategy: Full Batch training\n")
        sc_dataloader = DataLoader(
            dataset=sc_dataset, batch_size=sc_batch_size, shuffle=False, num_workers=4, drop_last=False)
        st_dataloader = DataLoader(dataset=st_dataset, batch_size=st_batch_size, shuffle=False, num_workers=4,
                                   drop_last=False)

    return sc_common, st_common, sc_label, st_label, sc_dataset, st_dataset, sc_dataloader, st_dataloader
