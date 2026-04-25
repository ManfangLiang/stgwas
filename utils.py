import glob
import numpy as np
from scipy.stats import chi2
import pandas as pd
from pathlib import Path

def train_val_split(data_dir, val_ratio: float = 0.2, seed: int = 42):
    """
    Split data into train and validation sets.
    
    Args:
        data_dir: Directory containing data files
        val_ratio: Ratio of validation set. If 0 or 1, returns all data as training set with empty validation set.
        seed: Random seed
    
    Returns:
        train_paths, val_paths: Lists of file paths
    """
    paths = glob.glob(f"{data_dir}/*")
    paths = np.array(paths)

    # If val_ratio is 0, no validation set
    if val_ratio == 0:
        return paths.tolist(), []

    rng = np.random.default_rng(seed)
    idx = np.arange(len(paths))
    rng.shuffle(idx)
    n_val = round(len(idx) * val_ratio)
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    train_paths = paths[train_idx].tolist()
    val_paths = paths[val_idx].tolist()
    return train_paths, val_paths


# GWAS QC function
def gwas_qc(gwas_path, save_dir, SNP, CHR, BP, A1, A2, Z=None, P=None, BETA=None, SE=None, N=None, MAF=None, EAF=None, MAF_threshold=0.05):

    df = pd.read_csv(gwas_path, sep="\t", compression="gzip", dtype={CHR: str})
    print(f"Original GWAS summary statistics: {df.shape[0]} SNPs")

    # Removing multi-allelic variants
    df = df.groupby([CHR, BP]).filter(lambda x: len(x) == 1)

    # Removing indels (assumes SNPs have REF and ALT of length 1)
    df = df.loc[df[A1].str.len() == 1, :]
    df = df.loc[df[A2].str.len() == 1, :]

    # Removing MHC complex region variants (assuming human genome)
    df = df.loc[~((df[CHR] == 6) &
                  (df[BP] > 25e6) &
                  (df[BP] < 36e6)), :]
    
    # Removing strand ambiguous variants
    ambig = [('G','C'), ('C','G'), ('T','A'), ('A','T')]
    mask = False
    for a, b in ambig:
        mask |= (df[A1] == a) & (df[A2] == b)
    df = df.loc[~mask, :]

    # Filtering by MAF
    if MAF is not None:
        df = df.loc[(df[MAF] > MAF_threshold) &
                    (df[MAF] < 1 - MAF_threshold), :]
    elif EAF is not None:
        MAF = "MAF"
        df[MAF] = np.minimum(df[EAF], 1 - df[EAF])
        df = df.loc[(df[MAF] > MAF_threshold) &
                    (df[MAF] < 1 - MAF_threshold), :]
    print(f"After QC, {df.shape[0]} SNPs remain.")

    # Computing Z-scores if not provided
    if Z is not None:
        pass
    elif P is not None and BETA is not None:
        Z = "Z"
        df[Z] = np.sqrt(chi2.isf(df[P], 1)) * np.where(df[BETA] < 0, -1, 1)
    else:
        Z = "Z"
        df[Z] = df[BETA] / df[SE]

    # Computing N if not provided
    if "N" in df.columns:
        pass
    else:
        df['N'] = df[N].sum(axis=1)

    # Select relevant columns
    df = df[[SNP, CHR, BP, A1, A2, Z, P, 'N']].rename(columns={SNP: 'SNP', CHR: 'CHR', BP: 'BP', A1: 'A1', A2: 'A2', Z: 'Z', P: 'P'})

    # Save cleaned GWAS summary statistics
    path = f"{save_dir}/{Path(gwas_path).stem}.sumstats.gz"
    df.to_csv(path, sep="\t", index=False, compression="gzip")
    print(f"Cleaned GWAS summary statistics saved to {path}")
    return df