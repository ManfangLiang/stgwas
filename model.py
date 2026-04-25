import torch
import torch.nn as nn
from layer import GATModel
from torch_geometric.nn import global_mean_pool
from sklearn.decomposition import NMF
import torch.nn.functional as F
import numpy as np

class GWASModel(nn.Module):
    def __init__(self, args, gnn_input_dim, x: torch.Tensor, gwas: torch.Tensor):
        super().__init__()
        self.args = args

        # Initialize D and U using NMF (use nmf_seed if specified, otherwise data_seed)
        if hasattr(args, 'nmf_seed') and args.nmf_seed is not None:
            nmf_seed = args.nmf_seed
        elif hasattr(args, 'data_seed'):
            nmf_seed = args.data_seed
        else:
            nmf_seed = 42
        
        D, self.W = self.init_D(x.detach().cpu().numpy(), gwas.detach().cpu().numpy(), self.args.dict_dim, random_state=nmf_seed)
        self.D = nn.Parameter(D)  # [G, K]

        # Initialize GNN encoder
        hidden_dim = self.args.gnn_dims[:-1] if len(self.args.gnn_dims) > 2 else self.args.gnn_dims[0]
        self.gnn_encoder = GATModel(
            input_dim=gnn_input_dim,
            output_dim=self.args.gnn_dims[-1],
            hidden_dim=hidden_dim,
            dropout=self.args.gnn_dropout,
        )

        if self.args.gnn_dims[-1] != self.args.dict_dim:
            raise ValueError(
                "Mean(h)-g alignment requires gnn_dims[-1] == dict_dim, "
                f"got {self.args.gnn_dims[-1]} and {self.args.dict_dim}."
            )

        # Load pretrained GNN weights if specified
        if hasattr(args, 'load_gnn_from') and args.load_gnn_from:
            self._load_gnn_weights(args.load_gnn_from)
            print(f"Loaded GNN weights from: {args.load_gnn_from}")
        
        # Freeze GNN first if requested (before MLP initialization)
        if hasattr(args, 'freeze_gnn') and args.freeze_gnn:
            self._freeze_gnn()
            print("GNN encoder frozen. h is used only for reconstruction/alignment, so only D is trainable.")

    def _load_gnn_weights(self, checkpoint_path):
        """Load GNN encoder weights from a checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # Handle different checkpoint formats
        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
        
        # Extract only GNN encoder weights
        gnn_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith('gnn_encoder.'):
                gnn_state_dict[key.replace('gnn_encoder.', '')] = value
        
        self.gnn_encoder.load_state_dict(gnn_state_dict)
        print(f"  Loaded {len(gnn_state_dict)} GNN parameters")

    def _freeze_gnn(self):
        """Freeze all parameters in the GNN encoder."""
        for param in self.gnn_encoder.parameters():
            param.requires_grad = False
        
        num_frozen = sum(p.numel() for p in self.gnn_encoder.parameters())
        print(f"  Frozen {num_frozen:,} GNN parameters")

    def init_D(self, X: np.ndarray, gwas: np.ndarray, K: int, random_state: int = 42) -> torch.Tensor:
        """
        Initialize dictionary D using NMF.
        
        Args:
            X: Gene expression matrix [N, G]
            gwas: GWAS scores [1, G]
            K: Number of topics
            random_state: Random seed for NMF initialization
            
        Returns:
            D: Dictionary matrix [G, K] as torch tensor
            W: Weight matrix [N, K] as numpy array
        """
        # mean_sq_X = (X ** 2).mean()
        # mean_sq_g = (gwas ** 2).mean()
        # N = X.shape[0]
        # lam = (N * mean_sq_X) / (mean_sq_g + 1e-8)
        # X_concat = np.vstack([X, np.sqrt(lam) * gwas])

        # model = NMF(n_components=K, init='nndsvd', random_state=random_state, max_iter=10000, tol=1e-4)
        # W = model.fit_transform(X_concat) # [N+1, K]
        # H = model.components_ # [K, G]

        # recon_X = ((X - W[:-1] @ H) ** 2).sum()
        # recon_g = ((np.sqrt(lam) * gwas - W[-1] @ H) ** 2).sum()
        # print("expr_loss:", recon_X, "gwas_loss:", recon_g * lam)

        # return torch.tensor(H.T, dtype=torch.float32), W[:-1]
        
        print(f"Initializing NMF with random_state={random_state}")
        model = NMF(n_components=K, init='nndsvd', random_state=random_state, max_iter=50000, tol=1e-4)
        W = model.fit_transform(X) # [N, K]
        H = model.components_ # [K, G]
        return torch.tensor(H.T, dtype=torch.float32), W

    # def project_X_to_topic(self, x: torch.Tensor, D_simplex: torch.Tensor) -> torch.Tensor:
    #     """Project gene expression x to topic space using dictionary D"""
    #     u, _, _ = non_negative_factorization(
    #             x.detach().cpu().numpy(), 
    #             H=D_simplex.detach().cpu().numpy().T,
    #             n_components=self.args.dict_dim,
    #             init='custom', 
    #             update_H=False,
    #             random_state=0, max_iter=10000, tol=1e-4
    #         )
    #     return torch.tensor(u, dtype=torch.float32)

    # def nnls_torchmin(self, H, X, w0=None) -> torch.Tensor:
    #     """Project gene expression x to topic space using dictionary D"""

    #     def residual(w):
    #         w_reshaped = F.softplus(w).reshape(X.shape[0], H.shape[0])
    #         return (w_reshaped @ H - X).reshape(-1)
        
    #     if w0 is None:
    #         w0 = torch.zeros(X.shape[0] * H.shape[0], dtype=X.dtype)

    #     res = least_squares(
    #         residual,
    #         w0,
    #         # bounds=(0, float('inf')),
    #     )
    #     result = F.softplus(res.x).reshape(X.shape[0], H.shape[0])
    #     return result

    def forward(
            self, 
            x: torch.Tensor,  # [N, G] - N = B x Nt cells, G genes
            # x_scaled: torch.Tensor,  # [N, G] - scaled gene expression
            edge_index: torch.Tensor,  # [2, E] - edge indices of x
            gwas: torch.Tensor,  # [1, G] - GWAS
            batch: torch.Tensor = None,  # [N] - batch vector mapping each node to its graph
        ):
        # Ensure D is non-negative
        D_pos = F.relu(self.D)
        # print((((self.D < 0.0).sum().item() / self.D.numel()) *100).round(), "% negative values in D")
        # Normalize D to be simplex
        D_simplex = D_pos / (D_pos.sum(dim=1, keepdim=True))
        # D_simplex = D_pos / (D_pos.sum(dim=0, keepdim=True))
        # D_simplex = D_pos
        # HtH = torch.matmul(D_simplex.T, D_simplex)
        # u = torch.linalg.lstsq(D_simplex, x.T).solution.T  # [N, K]
        # u = F.relu(u)  # Ensure non-negative
        # u = self.nnls_torchmin(D_simplex.T, x)  # [N, K]
        # XH = torch.matmul(x, D_simplex)
        # u = torch.linalg.solve(HtH, XH.T).T # [N, K]
        # u = F.relu(u)  # Ensure non-negative
        u = x @ D_simplex  # [N, G] @ [G, K] -> [N, K]
        u_l2_norm = torch.norm(u, p=2, dim=1, keepdim=True) + 1e-8
        u = u / u_l2_norm  # L2 normalize u

        # GWAS prior in topic space
        # rho = torch.linalg.lstsq(D_simplex, gwas.T).solution.squeeze(-1) # shape [K, 1] -> [K]
        # rho = F.relu(rho)
        # rho = self.nnls_torchmin(D_simplex.T, gwas).squeeze(0) # shape [1, K] -> [K]
        # gwasH = torch.matmul(gwas, D_simplex).squeeze(0) # [K]
        # rho = torch.linalg.solve(HtH, gwasH.T).T # shape [K]
        # rho = F.relu(rho)  # Ensure non-negative
        rho = (gwas @ D_simplex).squeeze(0)  # [1, G] @ [G, K] -> [K]
        # GWAS gating topic contribution vector
        if self.args.gwas_norm == "minmax":
            denom = (rho.max() - rho.min()).clamp_min(1e-8)
            g = (rho - rho.min()) / denom
        elif self.args.gwas_norm == "zscore":
            g = (rho - rho.mean()) / rho.std().clamp_min(1e-8)
        elif self.args.gwas_norm == "tanh_zscore":
            z = (rho - rho.mean()) / rho.std().clamp_min(1e-8)
            g = torch.tanh(z)
        elif self.args.gwas_norm == "none":
            g = rho
        else:
            raise ValueError(f"Unsupported gwas_norm: {self.args.gwas_norm}")

        # GNN (-inf, inf)
        # h, x_recon = self.gnn_encoder(x_scaled, edge_index) # [N, G] -> [N, d]
        h, x_recon = self.gnn_encoder(x, edge_index) # [N, G] -> [N, d]
        
        # Normalize h only for alignment/visualization; keep raw h for reconstruction.
        h_align = F.softplus(h)  # Ensure non-negativity for interpretability in alignment/visualization
        h_align = F.normalize(h_align, p=2, dim=1, eps=1e-8)

        # Compute score per cell
        scores = (h_align * u) @ g  # [N, K] @ [K] -> [N]

        # slice-level prediction
        logit = global_mean_pool(scores, batch)
        prob = F.sigmoid(logit)  # [B]

        return {
            "scores": scores,
            "logit": logit,
            "prob": prob,
            "h": h,
            "h_align": h_align,
            "u": u,
            "theta": h_align,
            "rho": rho,
            "g": g,
            "D": D_simplex,
            "x_recon": x_recon,
        }
