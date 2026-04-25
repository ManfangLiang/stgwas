import torch
import torch.nn as nn
import torch.nn.functional as F

class Loss():
    # Loss functions
    @staticmethod
    def clf_loss(logit: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Binary cross entropy loss with logits

        Args:
            logit: [B], predicted logits from model
            y: [B], binary labels {0, 1}

        Returns: 
            scalar loss
        """
        valid = ~torch.isnan(y)  # Filter out NaN labels
        if not valid.any():
            return torch.tensor(0.0)
        criterion = torch.nn.BCEWithLogitsLoss()
        loss = criterion(logit[valid], y[valid])
        return loss

    @staticmethod
    def align_loss(theta: torch.Tensor, g: torch.Tensor, kernel="rbf") -> torch.Tensor:
        """Emprical maximum mean discrepancy. The lower the result
        the more evidence that distributions are the same.

        Args:
            x: first sample, distribution P
            y: second sample, distribution Q
            kernel: kernel type such as "multiscale" or "rbf"
        """
        device = theta.device

        x = theta.mean(dim=0, keepdim=True)  # [1, K]
        y = g.unsqueeze(0)  # [1, K]

        xx, yy, zz = torch.mm(x, x.t()), torch.mm(y, y.t()), torch.mm(x, y.t())
        rx = (xx.diag().unsqueeze(0).expand_as(xx))
        ry = (yy.diag().unsqueeze(0).expand_as(yy))

        dxx = rx.t() + rx - 2. * xx # Used for A in (1)
        dyy = ry.t() + ry - 2. * yy # Used for B in (1)
        dxy = rx.t() + ry - 2. * zz # Used for C in (1)

        XX, YY, XY = (torch.zeros(xx.shape).to(device),
                    torch.zeros(xx.shape).to(device),
                    torch.zeros(xx.shape).to(device))

        if kernel == "multiscale":

            bandwidth_range = [0.2, 0.5, 0.9, 1.3]
            for a in bandwidth_range:
                XX += a**2 * (a**2 + dxx)**-1
                YY += a**2 * (a**2 + dyy)**-1
                XY += a**2 * (a**2 + dxy)**-1

        if kernel == "rbf":

            bandwidth_range = [10, 15, 20, 50]
            for a in bandwidth_range:
                XX += torch.exp(-0.5*dxx/a)
                YY += torch.exp(-0.5*dyy/a)
                XY += torch.exp(-0.5*dxy/a)

        return torch.mean(XX + YY - 2. * XY)

    # @staticmethod
    # def align_loss(theta: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    #     theta_mean = theta.mean(dim=0, keepdim=True)  # [1, K]
    #     g = g.unsqueeze(0)  # [1, K]
    #     return F.mse_loss(theta_mean, g)

    @staticmethod
    def spatial_smooth_loss(scores_cell: torch.Tensor,
                            edge_index: torch.Tensor,
                            edge_wt: torch.Tensor | None = None) -> torch.Tensor:
        """
        Spatial smoothing loss to encourage neighboring cells to have similar scores

        Args:
            scores_cell: [N], predicted scores for each cell
            edge_index: [2, E], edge indices defining the neighborhood graph
            edge_wt: [E] or None, optional edge weights

        Returns:
            scalar loss
        """
        src, dst = edge_index[0], edge_index[1]
        diff = torch.square(scores_cell[src] - scores_cell[dst])   # [E]
        if edge_wt is not None:
            diff = diff * edge_wt
        return diff.sum()

    @staticmethod
    def l1_norm_theta(theta: torch.Tensor):
        return torch.linalg.norm(theta, ord=1)
    
    @staticmethod
    def l1_norm_D(D: torch.Tensor):
        return torch.linalg.norm(D, ord=1)

    @staticmethod
    def reconstruction_loss(x: torch.Tensor, x_recon: torch.Tensor):
        loss = F.mse_loss(x_recon, x)
        return loss

    @staticmethod
    def offdiag_loss(D: torch.Tensor):
        DtD = D.T @ D  # [K, K]
        # identity = torch.eye(DtD.shape[0], device=D.device)
        loss = F.mse_loss(DtD, torch.diag(torch.diag(DtD)))
        return loss

    @staticmethod
    def batch_loss(args, out, batch):
        # Calculate raw losses (unweighted)
        clf_loss_raw = Loss.clf_loss(out['logit'], batch.y)
        align_loss_raw = Loss.align_loss(out['h_align'], out['g'])
        spatial_smooth_loss_raw = Loss.spatial_smooth_loss(out['scores'], batch.edge_index)
        l1_norm_theta_raw = Loss.l1_norm_theta(out['h_align'])
        l1_norm_D_raw = Loss.l1_norm_D(out['D'])
        reconstruction_loss_raw = Loss.reconstruction_loss(batch.x, out['x_recon'])
        offdiag_loss_raw = Loss.offdiag_loss(out['D'])

        # Calculate weighted losses
        clf_loss = args.lambda_clf * clf_loss_raw
        align_loss = args.lambda_align * align_loss_raw
        spatial_smooth_loss = args.lambda_sp * spatial_smooth_loss_raw
        l1_norm_theta = args.lambda_theta * l1_norm_theta_raw
        l1_norm_D = args.lambda_l1_D * l1_norm_D_raw
        reconstruction_loss = args.lambda_reconstruction * reconstruction_loss_raw
        offdiag_loss = args.lambda_offdiag * offdiag_loss_raw

        loss = clf_loss + align_loss + spatial_smooth_loss + l1_norm_theta + l1_norm_D + reconstruction_loss + offdiag_loss

        return { 
            "loss": loss, 
            "clf_loss": clf_loss, 
            "align_loss": align_loss, 
            "spatial_smooth_loss": spatial_smooth_loss, 
            "l1_norm_theta": l1_norm_theta, 
            "l1_norm_D": l1_norm_D, 
            "reconstruction_loss": reconstruction_loss,
            "offdiag_loss": offdiag_loss,
            # Raw losses (unweighted)
            "clf_loss_raw": clf_loss_raw,
            "align_loss_raw": align_loss_raw,
            "spatial_smooth_loss_raw": spatial_smooth_loss_raw,
            "l1_norm_theta_raw": l1_norm_theta_raw,
            "l1_norm_D_raw": l1_norm_D_raw,
            "reconstruction_loss_raw": reconstruction_loss_raw,
            "offdiag_loss_raw": offdiag_loss_raw,
        }

    @staticmethod
    def batch_acc(prob, y, tot_correct, tot_n):
        valid = ~torch.isnan(y)  # Filter out NaN labels
        if not valid.any():
            return tot_correct, tot_n

        prob = prob[valid]
        y = y[valid]

        pred = (prob >= 0.5).long()
        y = y.long()

        tot_correct += (pred == y).long().sum().item()
        tot_n += len(y)

        return tot_correct, tot_n