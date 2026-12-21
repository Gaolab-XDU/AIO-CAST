import os
import torch
import argparse
import scanpy as sc
from utils import setup_seed
from AIO_CAST import AIO_CAST
from preprocess import data_preprocess


def main():
    # --- 1. Define Command-Line Arguments ---
    parser = argparse.ArgumentParser(description='AIO-CAST')

    # [Data Path Settings]
    # --dataset: Name of the main dataset directory
    parser.add_argument('--dataset', default='MOP', help='dataset setting')
    # --data_dir: Root directory for data storage
    parser.add_argument('--data_dir', default=r'./data')
    # --sc_name: Filename of the reference scRNA-seq data (without .h5ad extension)
    parser.add_argument('--sc_name', default='mop_sn')
    # --st_name: Filename of the target spatial transcriptomics data (without .h5ad extension)
    parser.add_argument('--st_name', default='mop_merfish')

    # [Basic Experiment Settings]
    # --seed: Random seed for reproducibility
    parser.add_argument('--seed', type=int, default=1, metavar='S', help='random seed')

    # [Model Hyperparameters]
    # --epochs: Number of training epochs
    parser.add_argument('--epochs', type=int, default=100)
    # --hidden_dims: List of dimensions for the encoder hidden layers
    parser.add_argument('--hidden_dims', type=list, default=[256, 128])
    # --hidden_mlp: Dimension of the classifier MLP layer
    parser.add_argument('--hidden_mlp', type=int, default=128)
    # --latent_dim: Dimension of the intermediate latent embedding space
    parser.add_argument('--latent_dim', type=int, default=64)
    # --cls_dim: Input dimension for the classification layer
    parser.add_argument('--cls_dim', type=int, default=512)
    # --hidden_act: The activation of autoencoder
    parser.add_argument('--hidden_act', type=str, default='relu')
    # --batch_size: Batch size
    parser.add_argument('--batch_size', type=int, default=4096)
    # --lr: Learning rate
    parser.add_argument('--lr', type=float, default=1e-4)
    # --wd: Weight decay
    parser.add_argument('--wd', type=float, default=1e-3)
    # --n_cls: Number of known cell types
    parser.add_argument('--n_cls', type=int, default=22)
    # --unlabeled_weights: The contribution of the unannotated data in AIO loss
    parser.add_argument('--unlabeled_weights', type=float, default=0)
    # --unknown_val: Whether to evaluate unknown classes
    parser.add_argument('--unknown_val', type=bool, default=False)
    # --best_f1_thre: The threshold of training F1 score in _decide_checkpoint_backup
    parser.add_argument('--best_f1_thre', type=float, default=0.85)
    # --eps: Epsilon for AMI improvement comparison
    parser.add_argument('--eps', type=float, default=1e-4)
    # --smooth_eps: The degree of smoothness
    parser.add_argument('--smooth_eps', type=float, default=0.1)

    # [Downsampling/Robustness Testing Settings]
    parser.add_argument('--downsample_strategy', type=str, default=None,
                        help='downsampling strategy to use')
    parser.add_argument('--downsample_param', type=float, default=1,
                        help='parameter p for downsampling')

    # Parse arguments
    args = parser.parse_args()

    # --- 2. Environment Configuration ---
    # Automatically detect if GPU is available
    args.cuda = torch.cuda.is_available()
    args.device = torch.device("cuda" if args.cuda else "cpu")

    # Set global random seed
    setup_seed(args.seed)

    # --- 3. Data Loading ---
    # Construct full data path: ./data/Breast Cancer/
    data_load_dir = os.path.join(args.data_dir, args.dataset)  #
    # Construct specific file paths
    sc_file = os.path.join(data_load_dir, f"{args.sc_name}.h5ad")
    st_file = os.path.join(data_load_dir, f"{args.st_name}.h5ad")

    print(f"Loading Data from: {data_load_dir}")
    # Load .h5ad data using scanpy
    sc_dataset = sc.read_h5ad(sc_file)
    st_dataset = sc.read_h5ad(st_file)

    # --- 4. Result Saving Path Settings ---
    dataset_name = f"{args.sc_name}_{args.st_name}"

    # Determine result directory based on whether a downsampling strategy is used
    if args.downsample_strategy is None:
        save_dir = os.path.join("./results", dataset_name)
    else:
        save_dir = os.path.join("./results", dataset_name,
                                args.downsample_strategy,
                                str(args.downsample_param))

    # Create result directory (if it does not exist)
    os.makedirs(save_dir, exist_ok=True)

    # --- 5. Data Preprocessing ---
    # The data_preprocess function typically performs: gene intersection, normalization, log transformation, etc.
    # Returns common_data containing merged feature matrices
    common_data = data_preprocess(sc_dataset, st_dataset, save_dir, st_label=True, robustness_setting=False,
                                  downsample_strategy=args.downsample_strategy, downsample_param=args.downsample_param)

    # --- 6. Model Initialization and Training ---
    # Initialize AIO-CAST model instance
    aio_cast = AIO_CAST(args, common_data, save_dir)

    # Start training process (calculating Reconstruction Loss, Cross-Entropy Loss, AIO Loss)
    print("Start Training...")
    aio_cast.train()


if __name__ == '__main__':
    main()

