import torch
import torch.optim as optim
from torch_geometric.loader import DataLoader

from model import GWASModel
from visualize import (
    w_clustering, spatial_plot, loss_plot, loss_terms_plot, acc_plot,
    cluster_plot, heatmap_sample, heatmap_prior, spatial_theta_u_mean,
    spatial_theta_g_u_g
)
from collections import defaultdict
import json
from pathlib import Path
from loss import Loss
from datetime import datetime
import pandas as pd
import numpy as np


class Trainer():
    def __init__(self, args, train_ds, val_ds, gwas, device):
        self.args = args
        self.device = device

        # Setup output directory structure
        self.work_dir = Path(self.args.work_dir)
        self._setup_output_dirs()

        # Data loaders
        self.gwas = gwas.to(self.device)
        self.train_loader = DataLoader(train_ds, batch_size=self.args.batch_size, shuffle=True)
        
        # Create validation loader only if validation set is not empty
        if len(val_ds) > 0:
            self.val_loader = DataLoader(val_ds, batch_size=self.args.batch_size, shuffle=False)
        else:
            self.val_loader = None

        # Load all training data in one batch to initialize D
        train_all_loader = DataLoader(train_ds, batch_size=len(train_ds), shuffle=False)

        # Initialize model and optimizer
        gcn_input_dim = self.gwas.shape[1]  # Number of genes in GWAS
        self.model = GWASModel(args, gcn_input_dim, next(iter(train_all_loader)).x, self.gwas).to(self.device)
        
        # Visualize initial W clustering
        w_clustering(self.model.W, next(iter(train_all_loader)).coords, k=self.args.cluster_k, fig_dir=self.work_dir)
        
        # Optimizer with different learning rates for D and other parameters
        self.optimizer = optim.AdamW([
            {"params": [self.model.D], "lr": self.args.lr * 1, "weight_decay": self.args.wd},
            {"params": [param for name, param in self.model.named_parameters() if name != "D"],
             "lr": self.args.lr, "weight_decay": self.args.wd},
        ])

        # Print trainable parameters
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                print(f"Parameter: {name}, Shape: {param.shape}")

        # Initialize training state
        if self.args.resume:
            self._load_checkpoint()
        else:
            self.start_epoch = 1
            self.best_va_loss = float("inf")
            self._no_improve = 0
            self._best_epoch = 0
            self.history = defaultdict(list)

    def _setup_output_dirs(self):
        """Setup organized output directory structure."""
        self.work_dir.mkdir(parents=True, exist_ok=True)
        
        # Performance folder
        self.performance_dir = self.work_dir / "performance"
        self.performance_dir.mkdir(parents=True, exist_ok=True)
        
        # Model folder
        self.model_dir = self.work_dir / "model"
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.last_ckpt_path = self.model_dir / "last.ckpt"
        self.best_ckpt_path = self.model_dir / "best.ckpt"
        self.best_model_path = self.model_dir / "best_model.pth"
        
        # Weights folder with subfolders
        self.weights_dir = self.work_dir / "weights"
        self.weights_D_dir = self.weights_dir / "D"
        self.weights_h_dir = self.weights_dir / "h"
        self.weights_u_dir = self.weights_dir / "u"
        self.weights_theta_dir = self.weights_dir / "theta"
        self.weights_rho_dir = self.weights_dir / "rho"
        self.weights_g_dir = self.weights_dir / "g"
        self.weights_sample_vis_dir = self.weights_dir / "sample_vis"  # per-sample h/theta/u heatmaps
        self.weights_prior_vis_dir = self.weights_dir / "prior_vis"  # per-epoch D/rho/g heatmaps
        self.weights_theta_u_vis_dir = self.weights_dir / "theta_u_vis"  # per-sample theta/u mean spatial plots
        self.weights_theta_g_u_g_vis_dir = self.weights_dir / "theta_g_u_g_vis"  # per-sample theta@g/u@g mean spatial plots
        
        for d in [self.weights_D_dir, self.weights_h_dir, self.weights_u_dir, 
                  self.weights_theta_dir, self.weights_rho_dir, self.weights_g_dir,
                  self.weights_sample_vis_dir, self.weights_prior_vis_dir,
                  self.weights_theta_u_vis_dir, self.weights_theta_g_u_g_vis_dir]:
            d.mkdir(parents=True, exist_ok=True)
        
        # Train results folder
        self.train_results_dir = self.work_dir / "train_results"
        self.train_vis_scores_dir = self.train_results_dir / "vis_scores"
        self.train_vis_clusters_dir = self.train_results_dir / "vis_clusters"
        self.train_vis_scores_dir.mkdir(parents=True, exist_ok=True)
        self.train_vis_clusters_dir.mkdir(parents=True, exist_ok=True)
        
        # Val results folder
        self.val_results_dir = self.work_dir / "val_results"
        self.val_vis_scores_dir = self.val_results_dir / "vis_scores"
        self.val_vis_clusters_dir = self.val_results_dir / "vis_clusters"
        self.val_vis_scores_dir.mkdir(parents=True, exist_ok=True)
        self.val_vis_clusters_dir.mkdir(parents=True, exist_ok=True)

    def _save_checkpoint(self, epoch, is_best=False):
        """Save checkpoint with all training state."""
        ckpt = {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optim": self.optimizer.state_dict(),
            "history": dict(self.history),
            "best_va_loss": self.best_va_loss,
            "_no_improve": self._no_improve,
            "_best_epoch": self._best_epoch,
            "args": vars(self.args),
        }
        torch.save(ckpt, self.last_ckpt_path)
        
        if is_best:
            # Save best model for inference
            torch.save(self.model.state_dict(), self.best_model_path)
            # Save best checkpoint for resuming
            torch.save(ckpt, self.best_ckpt_path)
            print(f"Saved best model to {self.best_model_path}")

    def _load_checkpoint(self):
        """Load checkpoint to resume training."""
        # Try to load last checkpoint first, then best checkpoint
        if self.last_ckpt_path.exists():
            path = self.last_ckpt_path
        elif self.best_ckpt_path.exists():
            path = self.best_ckpt_path
        else:
            print("No checkpoint found, starting fresh.")
            self.start_epoch = 1
            self.best_va_loss = float("inf")
            self._no_improve = 0
            self.history = defaultdict(list)
            return

        print(f"Loading checkpoint from {path}...")
        ckpt = torch.load(path, map_location=self.device)
        
        # Restore model and optimizer state
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optim"])
        
        # Restore training state
        self.history = defaultdict(list, ckpt.get("history", {}))
        self.start_epoch = ckpt.get("epoch", 0) + 1
        self.best_va_loss = ckpt.get("best_va_loss", float("inf"))
        self._no_improve = ckpt.get("_no_improve", 0)
        self._best_epoch = ckpt.get("_best_epoch", 0)
        
        print(f"Resumed from epoch {self.start_epoch}, best_val_loss={self.best_va_loss:.4f}")

    def _save_performance_metrics(self, epoch):
        """Save performance metrics and visualizations."""
        # Save loss history as CSV
        loss_csv_path = self.performance_dir / "loss_history.csv"
        df_history = pd.DataFrame({
            'epoch': range(1, len(self.history["train_loss"]) + 1),
            'train_loss': [x['loss'] for x in self.history["train_loss"]],
            'val_loss': [x['loss'] for x in self.history["val_loss"]],
        })
        
        # Add individual loss terms
        if len(self.history["train_loss"]) > 0:
            loss_terms_cols = list(self.history["train_loss"][0].keys())
            for col in loss_terms_cols:
                if col != 'loss':
                    df_history[f'train_{col}'] = [x[col] for x in self.history["train_loss"]]
                    df_history[f'val_{col}'] = [x[col] for x in self.history["val_loss"]]

        df_history.to_csv(loss_csv_path, index=False)
        
        # Save accuracy history as CSV
        acc_csv_path = self.performance_dir / "acc_history.csv"
        df_acc = pd.DataFrame({
            'epoch': range(1, len(self.history["train_acc"]) + 1),
            'train_acc': self.history["train_acc"],
            'val_acc': self.history["val_acc"],
        })
        df_acc.to_csv(acc_csv_path, index=False)
        
        # Plot losses
        df_tr_history = pd.DataFrame(self.history["train_loss"])
        df_val_history = pd.DataFrame(self.history["val_loss"])
        
        loss_plot(df_tr_history["loss"], df_val_history["loss"], self.performance_dir)
        
        # Plot individual loss terms (both weighted and raw)
        # Include all loss term columns except 'loss'
        loss_terms_cols = [col for col in df_tr_history.columns if col != 'loss']
        if loss_terms_cols:
            # Pass lambda weights to filter out zero-weighted raw losses
            lambda_weights = {
                'clf_loss': self.args.lambda_clf,
                'align_loss': self.args.lambda_align,
                'spatial_smooth_loss': self.args.lambda_sp,
                'l1_norm_theta': self.args.lambda_theta,
                'l1_norm_D': self.args.lambda_l1_D,
                'reconstruction_loss': self.args.lambda_reconstruction,
            }
            loss_terms_plot(df_tr_history[loss_terms_cols], df_val_history[loss_terms_cols], 
                           self.performance_dir, lambda_weights)
        
        # Plot accuracy
        acc_plot(self.history["train_acc"], self.history["val_acc"], self.performance_dir)

    def _save_weights(self, out, epoch):
        """Save interpretable parameters for current epoch."""
        # Convert to numpy
        D = out['D'].cpu().numpy()
        rho = out['rho'].cpu().numpy()
        g = out['g'].cpu().numpy()
        
        # Save D
        np.save(self.weights_D_dir / f"D_epoch_{epoch}.npy", D)
        
        # Save rho
        np.save(self.weights_rho_dir / f"rho_epoch_{epoch}.npy", rho)
        
        # Save g
        np.save(self.weights_g_dir / f"g_epoch_{epoch}.npy", g)
        
    def train(self):
        """Main training loop."""
        has_val = self.val_loader is not None and len(self.val_loader.dataset) > 0
        
        for epoch in range(self.start_epoch, self.args.epochs + 1):
            # Train (only optimization, no metric collection)
            self._train_one_epoch(self.train_loader)
            
            # Decide whether to generate visualizations this epoch
            should_visualize = (epoch % self.args.plot_every == 0 or epoch == 1)
            
            # Evaluate on train set with updated parameters (always collect weights for train)
            tr_loss_terms, tr_acc = self._eval_and_visualize(
                self.train_loader, epoch, mode='train', 
                visualize=should_visualize, collect_weights=True
            )
            
            if has_val:
                # Evaluate on val set
                val_loss_terms, val_acc = self._eval_and_visualize(
                    self.val_loader, epoch, mode='val',
                    visualize=should_visualize, collect_weights=False
                )
            else:
                # No validation set - use training metrics for monitoring
                val_loss_terms, val_acc = tr_loss_terms, tr_acc

            # Update history
            self.history["train_loss"].append(tr_loss_terms)
            self.history["train_acc"].append(tr_acc)
            self.history["val_loss"].append(val_loss_terms)
            self.history["val_acc"].append(val_acc)

            tr_loss = tr_loss_terms["loss"]
            val_loss = val_loss_terms["loss"]

            # Log progress
            if has_val:
                print(
                    f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                    f"Epoch {epoch:03d}: train loss: {tr_loss:.4f} acc: {tr_acc:.3f} | "
                    f"val loss: {val_loss:.4f} acc: {val_acc:.3f}"
                )
            else:
                print(
                    f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                    f"Epoch {epoch:03d}: train loss: {tr_loss:.4f} acc: {tr_acc:.3f}"
                )

            # Check if best model
            is_best = False
            if val_loss < self.best_va_loss:
                # Calculate improvement
                improvement = self.best_va_loss - val_loss
                improvement_pct = (improvement / self.best_va_loss) * 100 if self.best_va_loss != float("inf") else 100
                
                # Check if improvement is significant (exceeds threshold)
                min_delta = getattr(self.args, 'min_delta', 0.0)  # default 0.0 for backward compatibility
                
                if improvement > min_delta:
                    self.best_va_loss = val_loss
                    self._best_epoch = epoch
                    is_best = True
                    self._no_improve = 0
                    metric_name = "val_loss" if has_val else "train_loss"
                    print(f"✓ New best model! {metric_name}={self.best_va_loss:.4f} "
                          f"(improved by {improvement:.4f} / {improvement_pct:.2f}%)")
                    
                    # Generate visualizations for best model if not already done
                    if not should_visualize:
                        print(f"Generating visualizations for best model at epoch {epoch}...")
                        self._eval_and_visualize(
                            self.train_loader, epoch, mode='train',
                            visualize=True, collect_weights=True
                        )
                        if has_val:
                            self._eval_and_visualize(
                                self.val_loader, epoch, mode='val',
                                visualize=True, collect_weights=False
                            )
                else:
                    self._no_improve += 1
                    print(f"  Loss improved by {improvement:.4f} ({improvement_pct:.2f}%), "
                          f"but below threshold ({min_delta:.4f}). No improvement count: {self._no_improve}")
            else:
                self._no_improve += 1

            # Save checkpoint
            self._save_checkpoint(epoch, is_best)
            
            # Save performance metrics
            self._save_performance_metrics(epoch)

            # Early stopping with detailed logging
            if epoch >= self.args.min_epochs:
                if self._no_improve >= self.args.patience:
                    print(f"\n{'='*70}")
                    print(f"Early stopping triggered at epoch {epoch}")
                    print(f"  Reason: No improvement for {self._no_improve} consecutive epochs")
                    print(f"  Best epoch: {self._best_epoch}")
                    print(f"  Best validation loss: {self.best_va_loss:.4f}")
                    print(f"  Current validation loss: {val_loss:.4f}")
                    print(f"  Epochs since best: {epoch - self._best_epoch}")
                    min_delta = getattr(self.args, 'min_delta', 0.0)
                    if min_delta > 0:
                        print(f"  Min improvement threshold: {min_delta:.4f}")
                    print(f"{'='*70}\n")
                    break
                elif self._no_improve > 0:
                    # Warning when getting close to patience
                    remaining = self.args.patience - self._no_improve
                    if remaining <= 3:
                        print(f"  ⚠ Warning: {remaining} epoch(s) until early stopping")
            else:
                # Still in minimum epochs period
                remaining_min = self.args.min_epochs - epoch
                if remaining_min <= 5 and epoch % 5 == 0:
                    print(f"  ℹ Minimum epochs: {remaining_min} epoch(s) remaining before early stopping can trigger")

        print("Training complete!")

    def _train_one_epoch(self, dataloader):
        """Train for one epoch (optimization only, no metric collection)."""
        self.model.train()
        
        for batch_idx, batch in enumerate(dataloader, 1):
            self._to_device_partial(batch)

            self.optimizer.zero_grad(set_to_none=True)

            # Forward pass
            # out = self.model(batch.x, batch.x_scaled, batch.edge_index, self.gwas, batch.batch)
            out = self.model(batch.x, batch.edge_index, self.gwas, batch.batch)
            loss_terms = Loss.batch_loss(self.args, out, batch)
            loss = loss_terms["loss"]

            # Backward pass and optimization
            loss.backward()
            self.optimizer.step()
            
            # Log batch progress
            if batch_idx % 10 == 0 or batch_idx == len(dataloader):
                print(f"  [{datetime.now().strftime('%H:%M:%S')}] "
                      f"Train Batch {batch_idx}/{len(dataloader)}: loss {loss.item():.4f}")

    @torch.no_grad()
    def _eval_and_visualize(self, dataloader, epoch, mode='train', visualize=False, collect_weights=False):
        """
        Evaluate on a dataset and optionally generate visualizations in a single forward pass.
        
        Args:
            dataloader: DataLoader for the dataset
            epoch: Current epoch number
            mode: 'train' or 'val'
            visualize: Whether to generate spatial/cluster visualizations
            collect_weights: Whether to collect and save weights (only for train mode)
        
        Returns:
            avg_loss: Dictionary of average losses
            acc: Accuracy
        """
        self.model.eval()
        
        # Setup directories if visualizing
        if visualize:
            if mode == 'train':
                vis_scores_dir = self.train_vis_scores_dir / f"epoch_{epoch}"
                vis_clusters_dir = self.train_vis_clusters_dir / f"epoch_{epoch}"
                pred_path = self.train_results_dir / f"predictions_epoch_{epoch}.csv"
            else:  # val
                vis_scores_dir = self.val_vis_scores_dir / f"epoch_{epoch}"
                vis_clusters_dir = self.val_vis_clusters_dir / f"epoch_{epoch}"
                pred_path = self.val_results_dir / f"predictions_epoch_{epoch}.csv"
            
            vis_scores_dir.mkdir(parents=True, exist_ok=True)
            vis_clusters_dir.mkdir(parents=True, exist_ok=True)
        
        all_losses = []
        all_probs = []
        all_labels = []
        sample_results = []

        # Single forward pass through all batches
        for batch in dataloader:
            self._to_device_partial(batch)

            # Forward pass with updated parameters
            # out = self.model(batch.x, batch.x_scaled, batch.edge_index, self.gwas, batch.batch)
            out = self.model(batch.x, batch.edge_index, self.gwas, batch.batch)
            loss_terms = Loss.batch_loss(self.args, out, batch)
                
            # Store loss terms
            all_losses.append({k: v.detach().item() for k, v in loss_terms.items()})
            
            # Store predictions and labels
            all_probs.extend(out['prob'].cpu().tolist())
            all_labels.extend(batch.y.cpu().tolist())
            
            # Process each sample if visualizing or collecting weights
            if visualize or collect_weights:
                for i in range(batch.num_graphs):
                    start = int(batch.ptr[i].item())
                    end = int(batch.ptr[i + 1].item())
                    sl = slice(start, end)

                    sample = batch.sample[i]
                    label = batch.y[i].cpu().item()
                    coords = batch.coords[sl].cpu().numpy()
                    scores = out['scores'][sl].cpu().numpy()
                    
                    h = out['h'][sl].cpu().numpy()  # [N, d]
                    theta = out['theta'][sl].cpu().numpy()  # [N, K]
                    u = out['u'][sl].cpu().numpy()  # [N, K]

                    # Save and visualize per-sample weights (only if collect_weights)
                    if collect_weights:
                        # Save arrays for each sample
                        np.save(self.weights_h_dir / f"{sample}_epoch_{epoch}.npy", h)
                        np.save(self.weights_theta_dir / f"{sample}_epoch_{epoch}.npy", theta)
                        np.save(self.weights_u_dir / f"{sample}_epoch_{epoch}.npy", u)
                        
                        # Create epoch-specific directory for sample visualizations
                        sample_vis_epoch_dir = self.weights_sample_vis_dir / f"epoch_{epoch}"
                        sample_vis_epoch_dir.mkdir(parents=True, exist_ok=True)
                        
                        # Visualize h, theta, u side-by-side for this sample
                        heatmap_sample(h, theta, u, epoch, sample, sample_vis_epoch_dir)
                        
                        # Create epoch-specific directory for theta/u spatial visualizations
                        theta_u_vis_epoch_dir = self.weights_theta_u_vis_dir / f"epoch_{epoch}"
                        theta_u_vis_epoch_dir.mkdir(parents=True, exist_ok=True)
                        
                        # Visualize spatial theta mean and u mean side-by-side
                        spatial_theta_u_mean(coords, theta, u, epoch, sample, theta_u_vis_epoch_dir)
                        
                        # Create epoch-specific directory for theta@g/u@g spatial visualizations
                        theta_g_u_g_vis_epoch_dir = self.weights_theta_g_u_g_vis_dir / f"epoch_{epoch}"
                        theta_g_u_g_vis_epoch_dir.mkdir(parents=True, exist_ok=True)
                        
                        # Visualize spatial theta@g mean and u@g mean side-by-side
                        g = out['g'].cpu().numpy()  # [K]
                        spatial_theta_g_u_g(coords, theta, u, g, epoch, sample, theta_g_u_g_vis_epoch_dir)

                    # Generate spatial/cluster visualizations if requested
                    if visualize:
                        spot_names = batch.spot_names[i]
                        
                        # Build scores DataFrame
                        scores_df = pd.DataFrame(
                            {
                                "x": coords[:, 0],
                                "y": coords[:, 1],
                                'score': scores,
                            }, 
                            index=spot_names,
                        )
                        
                        # Extract ground truth if available and mode is enabled
                        ground_truth = None
                        if self.args.use_ground_truth and hasattr(batch, 'ground_truth'):
                            ground_truth = batch.ground_truth[sl].cpu().numpy()
                            print(
                                f"Using ground truth for {sample}: "
                                f"{len(ground_truth)} spots for correlation visualization."
                            )
                        elif self.args.use_ground_truth:
                            print(
                                f"Warning: --use_ground_truth is enabled, but no ground truth "
                                f"was found for {sample}."
                            )
                        
                        # Save scores CSV once. When ground truth is present, spatial_plot
                        # will write the richer epoch-specific CSV with correlations.
                        if ground_truth is None:
                            scores_csv_path = vis_scores_dir / f"{sample}_scores.csv"
                            scores_df.to_csv(scores_csv_path, index=True)
                        
                        # Visualize scores
                        spatial_plot(scores_df, "score", epoch, sample, label, vis_scores_dir, ground_truth=ground_truth)
                        
                        # Visualize clusters
                        cluster_plot(coords, h, epoch, sample, k=self.args.cluster_k, fig_dir=vis_clusters_dir)

                        # Store predictions
                        predictions = {
                            "sample": sample,
                            "y": batch.y[i].item(),
                            "prob": out['prob'][i].item(),
                            "logit": out['logit'][i].item(),
                        }
                        sample_results.append(predictions)

        # Average losses over all batches
        avg_loss = pd.DataFrame(all_losses).mean().to_dict()
        
        # Calculate accuracy over entire dataset
        all_probs = torch.tensor(all_probs)
        all_labels = torch.tensor(all_labels)
        tot_correct, tot_n = Loss.batch_acc(all_probs, all_labels, 0, 0)
        acc = tot_correct / tot_n if tot_n > 0 else float('nan')
        
        # Save predictions if visualizing
        if visualize and sample_results:
            sample_results = pd.DataFrame(sample_results)
            sample_results.to_csv(pred_path, index=False)
        
        # Save weights and visualizations (only for train mode with collect_weights=True)
        if collect_weights and mode == 'train':
            # Get D, rho, g from last batch output (same for all samples)
            D = out['D'].cpu().numpy()  # [G, K]
            rho = out['rho'].cpu().numpy()  # [K]
            g = out['g'].cpu().numpy()  # [K]
            
            # Save D, rho, g parameters
            self._save_weights(out, epoch)
            
            # Visualize D, rho, g as prior (stacked vertically)
            prior = [{"D": D, "rho": rho, "g": g}]
            heatmap_prior(prior, epoch, self.weights_prior_vis_dir)

        return avg_loss, acc



    def _to_device_partial(self, batch):
        """Move selected batch attributes to device."""
        vars_gpu = ['x', 'edge_index', 'edge_wt', 'y', 'batch']
        for var in vars_gpu:
            if hasattr(batch, var):
                batch[var] = batch[var].to(self.device)
