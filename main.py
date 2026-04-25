import torch
import argparse
import scanpy as sc
from pathlib import Path
import pandas as pd

from preprocess import Preprocessor
from data import STDataset
from trainer import Trainer
from utils import train_val_split

import os
import random
import numpy as np

def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--work_dir", type=str, help="Directory to save checkpoints and logs")

    # Data
    parser.add_argument("--preprocess", action='store_true', help="Whether to preprocess the data")
    parser.add_argument("--st_dir", type=str, help="Path to directory containing spatial transcriptomics .h5ad files")
    parser.add_argument("--gwas_path", type=str, help="Path to GWAS summary statistics file (TSV)")
    parser.add_argument("--homolog_path", type=str, default=None, help="Path to homolog mapping file")
    parser.add_argument("--st_species", type=str, help="Column name for source species in homolog mapping file")
    parser.add_argument("--gwas_species", type=str, help="Column name for target species in homolog mapping file")
    parser.add_argument("--n_hvg", type=int, default=15000, help="Number of highly variable genes to select")
    parser.add_argument("--layer", type=str, default="X", help="Layer in AnnData to use for gene expression")
    parser.add_argument("--knn_k", type=int, default=10, help="Number of neighbors for KNN graph")
    parser.add_argument("--label", type=str, help="Slice labels")

    # Model 
    parser.add_argument("--alpha_init", type=float, default=1.0, help="Initial value for alpha parameter")
    parser.add_argument("--beta_init", type=float, default=1.0, help="Initial value for beta parameter")
    parser.add_argument("--gamma_init", type=float, default=0.0, help="Initial value for gamma parameter")
    parser.add_argument("--dict_dim", type=int, default=128, help="Dimensionality of the gene dictionary")
    parser.add_argument("--gnn_dims", type=int, nargs='+', default=[256, 256, 128], help="Dimensions for GNN layers")
    parser.add_argument("--gnn_dropout", type=float, default=0.0, help="Dropout rate for GNN")
    parser.add_argument("--gnn_batchnorm", action='store_true', help="Use batch normalization in GNN")
    parser.add_argument(
        "--gwas_norm",
        type=str,
        default="minmax",
        choices=["minmax", "zscore", "tanh_zscore", "none"],
        help="Normalization applied to GWAS topic prior rho before computing gating vector g",
    )

    # Trainer
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--wd", type=float, default=0.0, help="Weight decay")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--min_epochs", type=int, default=50, help="Minimum number of epochs before early stopping")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--resume", action='store_true', help="Resume training from checkpoint")
    parser.add_argument("--plot_every", type=int, default=5, 
                        help="Generate spatial plots every N epochs")
    parser.add_argument("--cluster_k", type=int, default=14, help="Number of clusters for k-means clustering")
    parser.add_argument('--min_delta', type=float, default=1e-4, 
                        help='Minimum improvement to qualify as improvement')

    # Loss
    parser.add_argument("--lambda_clf", type=float, default=1.0, help="Weight for classification loss")
    parser.add_argument("--lambda_align", type=float, default=1.0, help="Weight for alignment loss")
    parser.add_argument("--lambda_sp", type=float, default=0.0, help="Weight for spatial smoothness loss")
    parser.add_argument("--lambda_theta", type=float, default=0.0, help="Weight for L1 norm loss on theta")
    parser.add_argument("--lambda_l1_D", type=float, default=0.0, help="Weight for L1 norm loss on D")
    parser.add_argument("--lambda_reconstruction", type=float, default=1.0, help="Weight for reconstruction loss")
    parser.add_argument("--lambda_offdiag", type=float, default=0.0, help="Weight for off-diagonal loss on D")
    
    # Other
    parser.add_argument("--val_ratio", type=float, default=0.2, help="Proportion of data to use for validation (0 or 1 means no validation)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for data splitting and initialization")
    parser.add_argument("--data_seed", type=int, default=42, help="Random seed for data splitting (fixed across experiments)")
    parser.add_argument("--nmf_seed", type=int, default=None, help="Random seed for NMF initialization. If None, uses --data_seed")
    parser.add_argument("--model_seed", type=int, default=None, help="Random seed for model initialization (GNN/MLP weights). If None, uses --seed")
    parser.add_argument("--mlp_seed", type=int, default=None, help="Deprecated placeholder. MLP theta projection has been removed.")
    parser.add_argument("--freeze_gnn", action='store_true', help="Freeze GNN encoder weights so h stays fixed; only D remains trainable.")
    parser.add_argument("--load_gnn_from", type=str, default=None, help="Path to checkpoint file to load pretrained GNN weights from (e.g., best_model.pth or best.ckpt)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use for training (cuda or cpu)")
    parser.add_argument("--train_samples", type=str, nargs='+', default=None, help="List of samples to use for training")
    parser.add_argument("--val_samples", type=str, nargs='+', default=None, help="List of samples to use for validation")
    parser.add_argument("--use_ground_truth", action='store_true', help="Use ground truth scores for visualization comparison (for simulation data)")

    args = parser.parse_args()
    return args

def seed_everything(data_seed, model_seed=None):
    """
    Set seeds for reproducibility with separate control for data and model.
    
    Args:
        data_seed: Seed for data-related operations (splitting, NMF, DataLoader shuffle)
        model_seed: Seed for model initialization (GNN/MLP weights). If None, uses data_seed.
    """
    if model_seed is None:
        model_seed = data_seed
    
    # Set data-related seeds (NumPy, Python random)
    random.seed(data_seed)
    np.random.seed(data_seed)
    
    # Set model-related seeds (PyTorch)
    torch.manual_seed(model_seed)
    torch.cuda.manual_seed_all(model_seed)
    
    # Additional PyTorch deterministic settings
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # For sklearn/scanpy (some functions)
    os.environ['PYTHONHASHSEED'] = str(data_seed)
    
    print(f"Seeds set - Data: {data_seed}, Model: {model_seed}")

def main():
    args = get_args()
    seed_everything(data_seed=args.data_seed, model_seed=args.model_seed)
    
    print("Device:", args.device)
    Path(args.work_dir).mkdir(parents=True, exist_ok=True)

    # Preprocess data
    if args.preprocess:
        print("---Start preprocessing...")
        preprocessor = Preprocessor(args)
        preprocessor()
    else:
        print("---Skip preprocessing...")

    cleaned_pyg_dir = Path(args.work_dir) / "processed_data" / "pyg"
    cleaned_gwas_path = Path(args.work_dir) / "processed_data" / "gwas" / f"{Path(args.gwas_path).name}"

    # Train/validation split
    if args.train_samples is not None and args.val_samples is not None:
        train_paths = [Path(cleaned_pyg_dir) / f"{sample}.dict.pt" for sample in args.train_samples]
        val_paths = [Path(cleaned_pyg_dir) / f"{sample}.dict.pt" for sample in args.val_samples]
    else:
        train_paths, val_paths = train_val_split(cleaned_pyg_dir, val_ratio=args.val_ratio, seed=args.data_seed)
    
    print(f"Train set: {[Path(path).name for path in train_paths]} \nValidation set: {[Path(path).name for path in val_paths]}")

    # Load ST data
    train_ds = STDataset(train_paths)
    val_ds = STDataset(val_paths)
    print(f"ST data loaded: Train set size: {len(train_paths)}, Validation set size: {len(val_paths)}")
    
    # Load GWAS data
    gwas = pd.read_csv(cleaned_gwas_path, sep="\t", index_col=0)
    gwas = torch.tensor(gwas.values, dtype=torch.float).T  # [1, G]
    print(f"GWAS data loaded: {gwas.shape[1]} genes")

    # Initialize trainer
    gwasmodel = Trainer(args, train_ds, val_ds, gwas, device=args.device)

    # Train model
    print(f"\n---Start training on {gwasmodel.device}...")
    print(f"Total epochs: {args.epochs}, Batch size: {args.batch_size}, Learning rate: {args.lr}, Weight decay: {args.wd}, Patience: {args.patience}\n")
    gwasmodel.train()

    # # Load best model
    # state = torch.load(gwasmodel.best_model_path, map_location=args.device)
    # gwasmodel.model.load_state_dict(state)
    # # Predict on best model
    # val_preds = gwasmodel.out_dir / "val_preds"
    # train_preds = gwasmodel.out_dir / "train_preds"
    # gwasmodel.predict(gwasmodel.val_loader, val_preds)
    # gwasmodel.predict(gwasmodel.train_loader, train_preds)

if __name__ == '__main__':
    main()