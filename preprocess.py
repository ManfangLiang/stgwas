import scanpy as sc
import numpy as np
import pandas as pd
import glob
from pathlib import Path
from multiprocessing import Pool
from functools import partial
from torch_geometric.nn import knn_graph
from torch_geometric.utils import to_undirected
import torch
from scipy.stats import chi2

class Preprocessor():
    def __init__(self, args):
        self.work_dir = args.work_dir

        self.st_dir = args.st_dir
        self.gwas_path = args.gwas_path

        self.homolog_path = args.homolog_path
        self.st_species = args.st_species
        self.gwas_species = args.gwas_species

        self.layer = args.layer
        self.n_hvg = args.n_hvg
        self.label = args.label
        self.k = args.knn_k

        self.processed_gwas = Path(self.work_dir) / "processed_data" / "gwas"
        self.processed_adata = Path(self.work_dir) / "processed_data" / "ST"
        self.processed_pyg = Path(self.work_dir) / "processed_data" / "pyg"
        self.processed_gwas.mkdir(parents=True, exist_ok=True)
        self.processed_adata.mkdir(parents=True, exist_ok=True)
        self.processed_pyg.mkdir(parents=True, exist_ok=True)

    def __call__(self):
        if self.homolog_path is not None and self.st_species != self.gwas_species:
            # Load homolog mapping
            self.homolog_ser = pd.read_csv(self.homolog_path, sep="\t")
            self.homolog_ser.set_index(self.st_species, inplace=True)
            self.homolog_ser = self.homolog_ser[self.gwas_species]
        
        self.disease_genes = self._get_disease_genes(self.gwas_path, alpha=5e-8)

        # Load and preprocess raw adata files
        adata_paths = glob.glob(f"{self.st_dir}/*.h5ad")
        print(f"---Processing {len(adata_paths)} ST files...")
        with Pool() as pool:
            results = pool.map(self._preprocess_adata, adata_paths)
        self.genes = {adata_name: genes for adata_name, genes in results}

        # Load and preprocess raw GWAS data
        print("---Preprocessing GWAS data...")
        self.gwas = self._preprocess_gwas(self.gwas_path)
        self.genes["GWAS"] = set(self.gwas.index)
        print(f"GWAS contains {len(self.genes['GWAS'])} genes.")

        # Align genes between adatas and GWAS
        common = set.intersection(*self.genes.values())
        # Sort common genes by GWAS order
        common_genes = [gene for gene in self.gwas.index if gene in common]
        processed_adata_paths = glob.glob(f"{self.processed_adata}/*.h5ad")
        print(f"{len(common_genes)} common genes found between {len(processed_adata_paths)} slices and GWAS.")

        self.gwas = self.gwas.loc[common_genes]
        processed_gwas_path = Path(self.processed_gwas) / f"{Path(self.gwas_path).name}"
        self.gwas.to_csv(processed_gwas_path, sep="\t")
        print(f"Aligned GWAS data saved to {processed_gwas_path}.")

        print("---Aligning genes in ST files and converting into PyG...")
        with Pool() as pool:
            partial_func = partial(self._align_genes, label=self.label, out_pyg_dir=self.processed_pyg, common_genes=common_genes)
            pool.map(partial_func, processed_adata_paths)
        print()

    def _preprocess_adata(self, path, min_counts=50, min_cells=1):
        adata = sc.read_h5ad(path)

        # Filter genes and cells
        sc.pp.filter_genes(adata, min_cells=min_cells)
        # sc.pp.filter_cells(adata, min_counts=min_counts)

        adata.var_names_make_unique()
        if self.layer != "X":
            adata.X = adata.layers[self.layer].copy()
        sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=self.n_hvg)

        adata.layers["counts"] = adata.X.copy()

        # Normalize and log transform
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        # sc.pp.highly_variable_genes(adata, flavor="seurat", n_top_genes=self.n_hvg)

        mask = adata.var_names.isin(self.disease_genes) | adata.var.highly_variable
        adata = adata[:, mask].copy()
        # adata_scaled = sc.pp.scale(adata, zero_center=True, copy=True)
        # adata.layers["X_scaled"] = adata_scaled.X.copy()
        sc.pp.scale(adata, zero_center=False)

        if self.homolog_path is not None and self.st_species != self.gwas_species:
            adata = self._homolog_transform(adata)

        adata.write_h5ad(Path(self.processed_adata) / Path(path).name)

        print(f"{Path(path).name}: {adata.n_obs} cells, {adata.n_vars} genes after preprocessing.")
        return path, set(adata.var_names)

    def _get_disease_genes(self, path, alpha=5e-8):
        gwas = pd.read_csv(path, sep="\t", index_col=0)
        gwas = gwas.sort_values(by=gwas.columns[0], ascending=True)
        disease_genes = gwas.index[gwas.iloc[:, 0] < alpha]
        print(f"{len(disease_genes)} significant genes found in GWAS with alpha={alpha}.")
        # Limit to top 1000 significant genes
        n_sig = 1000
        if len(disease_genes) > n_sig:
            disease_genes = disease_genes[:n_sig]
        if self.homolog_path is not None and self.st_species != self.gwas_species:
            # Map significant GWAS genes back to ST species genes
            return self.homolog_ser[self.homolog_ser.isin(disease_genes)].index
        else:
            return disease_genes

    def _preprocess_gwas(self, path):
        gwas = pd.read_csv(path, sep="\t", index_col=0)
        gwas.iloc[:, 0] = chi2.isf(gwas, df=1).T # np.sqrt
        # gwas.iloc[:, 0] = np.sqrt(gwas.iloc[:, 0])
        return gwas

    def _homolog_transform(self, adata):
        adata = adata[:, adata.var_names.isin(self.homolog_ser.index)].copy()

        gene_mapping = pd.Series(
            self.homolog_ser.loc[adata.var_names].values, index=adata.var_names
        )

        adata.var[self.st_species] = adata.var_names.values

        # Convert var_names to human gene symbols
        adata.var_names = gene_mapping.values
        adata.var.index.name = self.gwas_species

        return adata

    def _align_genes(self, adata_path, common_genes, label, out_pyg_dir):
        sample = Path(adata_path).stem

        adata = sc.read_h5ad(adata_path)
        if list(adata.var_names) != common_genes:
            adata = adata[:, common_genes].copy()
            adata.write_h5ad(adata_path)

        X = adata.X
        if not isinstance(X, np.ndarray):
            X = X.toarray()
        x = torch.tensor(X, dtype=torch.float32)
        # X_scaled = adata.layers["X_scaled"]
        # if not isinstance(X_scaled, np.ndarray):
        #     X_scaled = X_scaled.toarray()
        # x_scaled = torch.tensor(X_scaled, dtype=torch.float32)
        y_val = adata.uns.get(label, float('nan'))
        y = torch.tensor(y_val, dtype=torch.float32)

        coords = torch.tensor(adata.obsm["spatial"], dtype=torch.float32)

        edge_index, edge_wt = self._build_graph(coords, self.k)

        data = {
            "sample": sample,
            "spot_names": list(adata.obs_names),
            "coords": coords,
            "x": x,
            # "x_scaled": x_scaled,
            "edge_index": edge_index,
            "edge_wt": edge_wt,
            "y": y,
        }
        
        # Add ground truth if available (for simulation data)
        if 'scores' in adata.obs.columns:
            ground_truth = torch.tensor(adata.obs['scores'].values, dtype=torch.float32)
            data['ground_truth'] = ground_truth

        out_path = Path(out_pyg_dir) / f"{sample}.dict.pt"
        torch.save(data, out_path)

        print(f"{sample}: {label}={y}, spots={adata.n_obs}, genes={adata.n_vars}, edges={len(edge_wt)}, average neighbors={edge_index.size(1) / adata.n_obs if adata.n_obs > 0 else 0}. PyG Data saved.")
        if torch.isnan(y):
            print(f"Warning: {sample} has no {label}")

    @staticmethod
    def _build_graph(coords: torch.tensor, k: int):
        # TODO: try different graphs
        edge_index = knn_graph(coords, k=k, loop=False)
        edge_index = to_undirected(edge_index, num_nodes=coords.size(0))
        edge_wt = torch.ones(edge_index.size(1), dtype=torch.float32)  # Unweighted graph
        return edge_index, edge_wt