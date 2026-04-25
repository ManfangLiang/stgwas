import pandas as pd
import plotly.express as px
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from matplotlib.colors import ListedColormap
import seaborn as sns

def w_clustering(W, coords, k, fig_dir):
    km = KMeans(n_clusters=k, n_init="auto", random_state=42)
    labels = km.fit_predict(W)

    # set figure dimensions and marker size
    width, height, dpi = 8, 8, 300

    # estimate point size based on figure dimensions, dpi, and number of points
    n_points = coords.shape[0]
    total_pixel_area = width * height * dpi**2
    avg_pixel_area_per_point = total_pixel_area / n_points
    # convert from px^2 to pt^2 (1 pt = 1/72 in)
    avg_point_area_pt2 = avg_pixel_area_per_point / (dpi/72)**2
    # scale down so points don't overlap too much
    s = avg_point_area_pt2 * 0.2

    cmap1 = plt.get_cmap('tab20')
    cmap2 = plt.get_cmap('Set2')
    n_points = coords.shape[0]
    total_pixel_area = width * height * dpi**2
    avg_pixel_area_per_point = total_pixel_area / n_points
    # convert from px^2 to pt^2 (1 pt = 1/72 in)
    avg_point_area_pt2 = avg_pixel_area_per_point / (dpi/72)**2
    # scale down so points don't overlap too much
    s = avg_point_area_pt2 * 0.2

    cmap1 = plt.get_cmap('tab20')
    cmap2 = plt.get_cmap('Set2')

    # both tab20 and Set2 are discrete colormaps with a .colors attribute
    combined_colors = list(cmap1.colors) + list(cmap2.colors)
    combined_cmap = ListedColormap(combined_colors, name='tab20_set2')

    plt.figure(figsize=(width, height))

    plt.gca().set_aspect('equal', adjustable='box')
    plt.scatter(coords[:, 0], coords[:, 1], c=labels, cmap=combined_cmap, s=s)
    plt.title(f"W Clustering")
    plt.colorbar(label='Label')
    output_file_png = Path(fig_dir) / f"W_Clustering.png"
    plt.savefig(output_file_png, dpi=dpi, bbox_inches='tight')
    plt.close()    

def spatial_plot(scores, col, epoch, sample, label, fig_dir, ground_truth=None):
    """
    Create spatial plot of predicted scores.
    
    Args:
        scores: DataFrame with columns 'x', 'y', and col (predicted scores)
        col: Column name to plot
        epoch: Current epoch number
        sample: Sample name
        label: Label for the plot
        fig_dir: Directory to save figure
        ground_truth: Optional array/Series with ground truth scores (for simulations)
    """
    # set figure dimensions and marker size
    width, height, dpi = 8, 8, 300

    # estimate point size based on figure dimensions, dpi, and number of points
    n_points = len(scores)
    total_pixel_area = width * height * dpi**2
    avg_pixel_area_per_point = total_pixel_area / n_points
    # convert from px^2 to pt^2 (1 pt = 1/72 in)
    avg_point_area_pt2 = avg_pixel_area_per_point / (dpi/72)**2
    # scale down so points don't overlap too much
    s = avg_point_area_pt2 * 0.2

    # Check if ground truth comparison is requested
    if ground_truth is not None:
        from scipy.stats import pearsonr, spearmanr
        
        # Calculate correlations
        pred_scores = scores[col].values
        true_scores = ground_truth if isinstance(ground_truth, np.ndarray) else ground_truth.values
        pearson_corr, pearson_pval = pearsonr(pred_scores, true_scores)
        spearman_corr, spearman_pval = spearmanr(pred_scores, true_scores)
        
        # Create single figure with predicted scores
        plt.figure(figsize=(width, height))
        plt.gca().set_aspect('equal', adjustable='box')
        plt.scatter(scores['x'], scores['y'], c=scores[col], cmap='RdYlBu_r', s=s)
        
        # Add correlation text to title
        title_text = f"{sample} - {label} (Epoch {epoch})\n"
        title_text += f"Pearson r = {pearson_corr:.4f} (p={pearson_pval:.2e}), "
        title_text += f"Spearman ρ = {spearman_corr:.4f} (p={spearman_pval:.2e})"
        plt.title(title_text, fontsize=10)
        plt.colorbar(label=col)
        
        output_file_png = Path(fig_dir) / f"{sample}.png"
        plt.savefig(output_file_png, dpi=dpi, bbox_inches='tight')
        plt.close()
        
        # Save scores with ground truth to CSV
        scores_with_truth = scores.copy()
        scores_with_truth['ground_truth'] = true_scores
        scores_with_truth['pearson_r'] = pearson_corr
        scores_with_truth['spearman_rho'] = spearman_corr
        csv_path = Path(fig_dir) / f"{sample}_scores_epoch_{epoch}.csv"
        scores_with_truth.to_csv(csv_path, index=True)
        
    else:
        # Original behavior: single plot
        plt.figure(figsize=(width, height))

        plt.gca().set_aspect('equal', adjustable='box')
        plt.scatter(scores['x'], scores['y'], c=scores[col], cmap='RdYlBu_r', s=s)
        plt.title(f"{sample} - {label} (Epoch {epoch})")
        plt.colorbar(label=col)
        # plt.show()
        output_file_png = Path(fig_dir) / f"{sample}.png"
        plt.savefig(output_file_png, dpi=dpi, bbox_inches='tight')
        plt.close()

    # px.defaults.template = "plotly_white"



    # # Create a Plotly Express scatter plot
    # fig = px.scatter(
    #     scores,
    #     x="x",
    #     y="y",
    #     color="score",
    #     color_continuous_scale="viridis",
    #     width=width,
    #     height=height,
    #     title=f"{sample_name}",
    # )
    # # set marker size
    # fig.update_traces(marker_size=size_val)

    # # Update colorbar to be at the bottom and horizontal
    # fig.update_layout(
    #     coloraxis_colorbar=dict(
    #         orientation="h",  # Make the colorbar horizontal
    #         x=0.5,  # Center the colorbar horizontally
    #         y=-0.0,  # Position below the plot
    #         xanchor="center",  # Anchor the colorbar at the center
    #         yanchor="top",  # Anchor the colorbar at the top to keep it just below the plot
    #         len=0.5,  # Length of the colorbar relative to the plot width
    #     )
    # )

    # # Remove gridlines, axis labels, and ticks
    # fig.update_xaxes(
    #     showgrid=False,  # Hide x-axis gridlines
    #     zeroline=False,  # Hide x-axis zero line
    #     showticklabels=False,  # Hide x-axis tick labels
    #     title=None,  # Remove x-axis title
    #     scaleanchor="y",  # Link the x-axis scale to the y-axis scale
    # )
    # fig.update_yaxes(
    #     showgrid=False,  # Hide y-axis gridlines
    #     zeroline=False,  # Hide y-axis zero line
    #     showticklabels=False,  # Hide y-axis tick labels
    #     title=None,  # Remove y-axis title
    # )

    # fig.update_layout(
    #     margin=dict(l=0, r=0, t=30, b=30)
    # )

    # # fig.show()
    # # Save the figure as a PNG file
    # output_file_png = f"spatial_plot.png"
    # fig.write_image(output_file_png)

def loss_plot(tot_tr_losses, tot_val_losses, fig_dir):
    """
    Plot the training and validation losses over epochs.
    
    Args:
        losses (dict): Dictionary containing 'train' and 'val' loss lists.
        fig_dir (str): Directory to save the plot.
    """
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(tot_tr_losses) + 1)

    plt.plot(epochs, tot_tr_losses, label='Training Loss', color='blue')
    plt.plot(epochs, tot_val_losses, label='Validation Loss', color='orange')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss Over Epochs')
    plt.legend()
    plt.grid(True)
    
    output_file_png = Path(fig_dir) / "loss_plot.png"
    plt.savefig(output_file_png, dpi=300, bbox_inches='tight')
    plt.close()

def loss_terms_plot(tr_loss_terms, val_loss_terms, fig_dir, lambda_weights=None):
    """
    Plot the individual loss terms over epochs.
    Creates two plots: one for weighted losses and one for raw (unweighted) losses.
    Only plots raw losses if their corresponding lambda weight is non-zero.
    
    Args:
        tr_loss_terms (pd.DataFrame): DataFrame containing train loss terms.
        val_loss_terms (pd.DataFrame): DataFrame containing val loss terms.
        fig_dir (str): Directory to save the plot.
        lambda_weights (dict, optional): Dictionary mapping loss term names to their lambda weights.
                                        Used to filter out raw losses with zero weights.
    """
    palette = [
        "#1f77b4","#ff7f0e","#2ca02c","#d62728",
        "#9467bd","#8c564b","#e377c2","#7f7f7f",
        "#bcbd22","#17becf", "#393b79"
    ]
    
    # Separate weighted and raw loss columns
    weighted_cols = [col for col in tr_loss_terms.columns if not col.endswith('_raw')]
    raw_cols = [col for col in tr_loss_terms.columns if col.endswith('_raw')]
    
    # Filter raw_cols to only include those with non-zero lambda weights
    if lambda_weights is not None:
        filtered_raw_cols = []
        for raw_col in raw_cols:
            # Remove '_raw' suffix to get the base loss name
            base_name = raw_col.replace('_raw', '')
            # Check if this loss has a non-zero weight
            if base_name in lambda_weights and lambda_weights[base_name] != 0.0:
                filtered_raw_cols.append(raw_col)
        raw_cols = filtered_raw_cols
    
    epochs = range(1, len(tr_loss_terms) + 1)
    
    # Plot 1: Weighted losses
    if weighted_cols:
        color_map = {term: palette[i % len(palette)] for i, term in enumerate(weighted_cols)}
        
        plt.figure(figsize=(10, 6))
        
        for term in weighted_cols:
            c = color_map[term]
            # Train
            plt.plot(
                epochs,
                tr_loss_terms[term].values,
                label=f"Train {term}",
                color=c,
                linestyle='-',
                linewidth=1.8
            )
            # Val
            plt.plot(
                epochs,
                val_loss_terms[term].values,
                label=f"Val {term}",
                color=c,
                linestyle='--',
                linewidth=1.8
            )

        plt.xlabel("Epoch")
        plt.ylabel("Loss Value")
        plt.title("Loss Terms (Weighted)")
        plt.legend(ncol=2, fontsize=9)
        plt.grid(True, alpha=0.3)
        plt.savefig(Path(fig_dir) / "loss_terms_weighted.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    # Plot 2: Raw (unweighted) losses - only for non-zero weighted losses
    if raw_cols:
        color_map = {term: palette[i % len(palette)] for i, term in enumerate(raw_cols)}
        
        plt.figure(figsize=(10, 6))
        
        for term in raw_cols:
            c = color_map[term]
            # Remove '_raw' suffix for cleaner labels
            clean_label = term.replace('_raw', '')
            
            # Train
            plt.plot(
                epochs,
                tr_loss_terms[term].values,
                label=f"Train {clean_label}",
                color=c,
                linestyle='-',
                linewidth=1.8
            )
            # Val
            plt.plot(
                epochs,
                val_loss_terms[term].values,
                label=f"Val {clean_label}",
                color=c,
                linestyle='--',
                linewidth=1.8
            )

        plt.xlabel("Epoch")
        plt.ylabel("Loss Value")
        plt.title("Loss Terms (Raw/Unweighted)")
        plt.legend(ncol=2, fontsize=9)
        plt.grid(True, alpha=0.3)
        plt.savefig(Path(fig_dir) / "loss_terms_raw.png", dpi=300, bbox_inches='tight')
        plt.close()
    else:
        print("Note: No raw loss terms to plot (all lambda weights are zero)")

def cluster_plot(coords, embeddings, epoch, sample, k, fig_dir):
    km = KMeans(n_clusters=k, n_init="auto", random_state=42)
    labels = km.fit_predict(embeddings)

    # set figure dimensions and marker size
    width, height, dpi = 8, 8, 300

    # estimate point size based on figure dimensions, dpi, and number of points
    n_points = embeddings.shape[0]
    total_pixel_area = width * height * dpi**2
    avg_pixel_area_per_point = total_pixel_area / n_points
    # convert from px^2 to pt^2 (1 pt = 1/72 in)
    avg_point_area_pt2 = avg_pixel_area_per_point / (dpi/72)**2
    # scale down so points don't overlap too much
    s = avg_point_area_pt2 * 0.2

    cmap1 = plt.get_cmap('tab20')
    cmap2 = plt.get_cmap('Set2')

    # both tab20 and Set2 are discrete colormaps with a .colors attribute
    combined_colors = list(cmap1.colors) + list(cmap2.colors)
    combined_cmap = ListedColormap(combined_colors, name='tab20_set2')

    plt.figure(figsize=(width, height))

    plt.gca().set_aspect('equal', adjustable='box')
    plt.scatter(coords[:, 0], coords[:, 1], c=labels, cmap=combined_cmap, s=s)
    plt.title(f"{sample} (Epoch {epoch})")
    plt.colorbar(label='Label')
    # plt.show()
    output_file_png = Path(fig_dir) / f"{sample}.png"
    plt.savefig(output_file_png, dpi=dpi, bbox_inches='tight')
    plt.close()

def heatmap_sample(h, theta, u, epoch, sample, fig_dir):
    """
    Plot h (Nxd), theta (NxK), and u (NxK) as three horizontally stacked heatmaps.
    """
    N, d = h.shape
    _, K = theta.shape

    # layout: 3 stacked axes with gaps
    fig = plt.figure(figsize=(15, 5))
    gs = fig.add_gridspec(nrows=1, ncols=3, width_ratios=[d, K, K], wspace=0.3)

    axH = fig.add_subplot(gs[0, 0])
    axT = fig.add_subplot(gs[0, 1], sharey=axH)
    axU = fig.add_subplot(gs[0, 2], sharey=axH)

    # h heatmap
    sns.heatmap(
        h, ax=axH, cmap="viridis",
        cbar=True, cbar_kws={"shrink": 0.9, "label": "h value"},
        xticklabels=False, yticklabels=False,
    )
    axH.set_title(f"h (Epoch {epoch})")
    axH.set_xlabel(f"d={d}")
    axH.set_ylabel(f"N={N}")

    # theta heatmap
    sns.heatmap(
        theta, ax=axT, cmap="viridis",
        cbar=True, cbar_kws={"shrink": 0.9, "label": "theta value"},
        xticklabels=False, yticklabels=False,
    )
    axT.set_title(f"theta (Epoch {epoch})")
    axT.set_xlabel(f"K={K}")

    # u heatmap
    sns.heatmap(
        u, ax=axU, cmap="viridis",
        cbar=True, cbar_kws={"shrink": 0.9, "label": "u value"},
        xticklabels=False, yticklabels=False,
    )
    axU.set_title(f"u (Epoch {epoch})")
    axU.set_xlabel(f"K={K}")

    out = Path(fig_dir) / f"{sample}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def heatmap_prior(prior, epoch, fig_dir):
    """
    Plot D (GxK) as a heatmap, with rho (1xK) and g (1xK) as two separate
    heatmap rows stacked below (not concatenated).
    """
    # to numpy
    D_np = np.array(prior[0]["D"])
    rho_np = np.array(prior[0]["rho"])
    g_np = np.array(prior[0]["g"])

    # ensure (1, K)
    rho_np = rho_np.reshape(1, -1)
    g_np = g_np.reshape(1, -1)

    G, K = D_np.shape

    # layout: 3 stacked axes with gaps
    fig = plt.figure(figsize=(10, 15))
    gs = fig.add_gridspec(nrows=3, ncols=1, height_ratios=[12, 0.9, 0.9], hspace=0.35)

    axD = fig.add_subplot(gs[0, 0])
    axR = fig.add_subplot(gs[1, 0], sharex=axD)
    axG = fig.add_subplot(gs[2, 0], sharex=axD)

    # D heatmap
    sns.heatmap(
        D_np, ax=axD, cmap="viridis",
        cbar=True, cbar_kws={"shrink": 0.9, "label": "D value"},
        xticklabels=False, yticklabels=False,
    )
    axD.set_title(f"D (G={G}, K={K}) — Epoch {epoch}")
    axD.set_ylabel("Gene")

    # rho (1 x K)
    sns.heatmap(
        rho_np, ax=axR, cmap="viridis",
        cbar=True, cbar_kws={"shrink": 0.9, "label": "rho"},
        xticklabels=False, yticklabels=False,
    )
    axR.set_ylabel("rho")

    # g (1 x K)
    sns.heatmap(
        g_np, ax=axG, cmap="viridis",
        cbar=True, cbar_kws={"shrink": 0.9, "label": "g"},
        xticklabels=True, yticklabels=False,
    )
    axG.set_ylabel("g")
    axG.set_xlabel("Dictionary Dimension (topic index)")

    # sparse xticks when K is large
    if K > 30:
        ticks = np.linspace(0.5, K - 0.5, 11)
        axG.set_xticks(ticks)
        axG.set_xticklabels([str(int(v)) for v in np.linspace(1, K, 11)])

    out = Path(fig_dir) / f"heatmap_prior_epoch_{epoch}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)

def hist_theta_g(theta, g, epoch, sample, fig_dir):
    """
    Plot density plot of theta and g overlaid.
    """


    plt.figure(figsize=(10, 6))

    # N = theta.shape[0]
    # # theta density plots
    # for n in range(N):
    #     sns.kdeplot(
    #         theta[n, :],
    #         label=f"theta {n+1}",
    #         alpha=0.2,
    #         linewidth=1,
    #         legend=False,
    #     )

    theta_mean = np.mean(theta, axis=0)  # [K]
    sns.kdeplot(
        theta_mean,
        label="theta",
        linewidth=1,
    )
    
    # g density plot
    sns.kdeplot(
        g,
        label="g",
        color="black",
        linestyle="--",
        linewidth=2,
    )

    plt.title(f"Density Plot - {sample} (Epoch {epoch})")
    plt.xlabel("Value")
    plt.ylabel("Density")
    plt.grid(True, alpha=0.3)

    out = Path(fig_dir) / f"{sample}.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()

def acc_plot(train_accs, val_accs, fig_dir):
    """
    Plot the training and validation accuracy over epochs.
    
    Args:
        train_accs (list): List of training accuracies.
        val_accs (list): List of validation accuracies.
        fig_dir (str or Path): Directory to save the plot.
    """
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_accs) + 1)

    plt.plot(epochs, train_accs, label='Training Accuracy', color='blue')
    plt.plot(epochs, val_accs, label='Validation Accuracy', color='orange')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy Over Epochs')
    plt.legend()
    plt.grid(True)
    
    output_file_png = Path(fig_dir) / "acc_plot.png"
    plt.savefig(output_file_png, dpi=300, bbox_inches='tight')
    plt.close()

def heatmap_weights_combined(D, rho, g, theta, u, epoch, fig_dir):
    """
    Plot D, rho, g, theta, u as horizontally stacked heatmaps (all transposed).
    All matrices are transposed so height = K for alignment.
    
    Args:
        D (np.ndarray): Dictionary matrix [G, K]
        rho (np.ndarray): GWAS prior in topic space [K] or [1, K]
        g (np.ndarray): Gating vector [K] or [1, K]
        theta (np.ndarray): GNN weights [N, K]
        u (np.ndarray): Topic contributions [N, K]
        epoch (int): Current epoch number
        fig_dir (str or Path): Directory to save the plot
    """
    # Transpose all matrices so height = K
    D_T = D.T  # [G, K] -> [K, G]
    K, G = D_T.shape
    
    # Ensure rho and g are [K, 1]
    rho = np.array(rho).reshape(-1, 1)  # [K] or [1,K] -> [K, 1]
    g = np.array(g).reshape(-1, 1)  # [K] or [1,K] -> [K, 1]
    
    # Transpose theta and u: [N, K] -> [K, N]
    theta_T = theta.T  # [N, K] -> [K, N]
    u_T = u.T  # [N, K] -> [K, N]
    _, N = theta_T.shape
    
    # Create figure with 5 subplots
    fig = plt.figure(figsize=(20, 6))
    gs = fig.add_gridspec(nrows=1, ncols=5, width_ratios=[G, 1, 1, N, N], wspace=0.4)
    
    axD = fig.add_subplot(gs[0, 0])
    axRho = fig.add_subplot(gs[0, 1], sharey=axD)
    axG = fig.add_subplot(gs[0, 2], sharey=axD)
    axTheta = fig.add_subplot(gs[0, 3], sharey=axD)
    axU = fig.add_subplot(gs[0, 4], sharey=axD)
    
    # Plot D^T [K, G]
    sns.heatmap(
        D_T, ax=axD, cmap="viridis",
        cbar=True, cbar_kws={"shrink": 0.9, "label": "D value"},
        xticklabels=False, yticklabels=True if K <= 30 else False,
    )
    axD.set_title(f"D^T (Epoch {epoch})")
    axD.set_xlabel(f"Genes (G={G})")
    axD.set_ylabel(f"Topics (K={K})")
    
    # Plot rho [K, 1]
    sns.heatmap(
        rho, ax=axRho, cmap="viridis",
        cbar=True, cbar_kws={"shrink": 0.9, "label": "rho"},
        xticklabels=False, yticklabels=False,
    )
    axRho.set_title("ρ^T")
    axRho.set_xlabel("")
    
    # Plot g [K, 1]
    sns.heatmap(
        g, ax=axG, cmap="viridis",
        cbar=True, cbar_kws={"shrink": 0.9, "label": "g"},
        xticklabels=False, yticklabels=False,
    )
    axG.set_title("g^T")
    axG.set_xlabel("")
    
    # Plot theta^T [K, N]
    sns.heatmap(
        theta_T, ax=axTheta, cmap="viridis",
        cbar=True, cbar_kws={"shrink": 0.9, "label": "theta"},
        xticklabels=False, yticklabels=False,
    )
    axTheta.set_title("θ^T")
    axTheta.set_xlabel(f"Spots (N={N})")
    
    # Plot u^T [K, N]
    sns.heatmap(
        u_T, ax=axU, cmap="viridis",
        cbar=True, cbar_kws={"shrink": 0.9, "label": "u"},
        xticklabels=False, yticklabels=False,
    )
    axU.set_title("u^T")
    axU.set_xlabel(f"Spots (N={N})")
    
    out = Path(fig_dir) / f"weights_combined_epoch_{epoch}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)

def heatmap_h(h, epoch, fig_dir):
    """
    Plot h [N, d] as a standalone heatmap.
    
    Args:
        h (np.ndarray): Hidden embeddings [N, d]
        epoch (int): Current epoch number
        fig_dir (str or Path): Directory to save the plot
    """
    N, d = h.shape
    
    fig, ax = plt.subplots(figsize=(max(8, d * 0.3), max(6, N * 0.05)))
    
    sns.heatmap(
        h, ax=ax, cmap="viridis",
        cbar=True, cbar_kws={"shrink": 0.9, "label": "h value"},
        xticklabels=False, yticklabels=False,
    )
    ax.set_title(f"h (Epoch {epoch})")
    ax.set_xlabel(f"Hidden Dimensions (d={d})")
    ax.set_ylabel(f"Spots (N={N})")
    
    out = Path(fig_dir) / f"h_epoch_{epoch}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)

def spatial_theta_u_mean(coords, theta, u, epoch, sample, fig_dir):
    """
    Plot mean theta and mean u as spatial scatter plots side-by-side.
    
    Args:
        coords (np.ndarray): Spatial coordinates [N, 2]
        theta (np.ndarray): Theta values [N, K]
        u (np.ndarray): U values [N, K]
        epoch (int): Current epoch number
        sample (str): Sample name
        fig_dir (str or Path): Directory to save the plot
    """
    # Compute mean across K dimension
    theta_mean = np.mean(theta, axis=1)  # [N, K] -> [N]
    u_mean = np.mean(u, axis=1)  # [N, K] -> [N]
    
    # Set figure dimensions
    width, height, dpi = 16, 8, 300
    
    # Estimate point size based on figure dimensions
    n_points = coords.shape[0]
    total_pixel_area = (width/2) * height * dpi**2  # divide by 2 for each subplot
    avg_pixel_area_per_point = total_pixel_area / n_points
    avg_point_area_pt2 = avg_pixel_area_per_point / (dpi/72)**2
    s = avg_point_area_pt2 * 0.2
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(width, height))
    
    # Plot theta mean
    ax1.set_aspect('equal', adjustable='box')
    scatter1 = ax1.scatter(coords[:, 0], coords[:, 1], c=theta_mean, cmap='viridis', s=s)
    ax1.set_title(f"Mean θ - {sample} (Epoch {epoch})")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    plt.colorbar(scatter1, ax=ax1, label='Mean θ')
    
    # Plot u mean
    ax2.set_aspect('equal', adjustable='box')
    scatter2 = ax2.scatter(coords[:, 0], coords[:, 1], c=u_mean, cmap='viridis', s=s)
    ax2.set_title(f"Mean u - {sample} (Epoch {epoch})")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    plt.colorbar(scatter2, ax=ax2, label='Mean u')
    
    plt.tight_layout()
    
    out = Path(fig_dir) / f"{sample}.png"
    fig.savefig(out, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def spatial_theta_g_u_g(coords, theta, u, g, epoch, sample, fig_dir):
    """
    Plot theta @ g and u @ g as spatial scatter plots side-by-side.
    Here @ means dot product (matrix multiplication).
    
    Args:
        coords (np.ndarray): Spatial coordinates [N, 2]
        theta (np.ndarray): Theta values [N, K]
        u (np.ndarray): U values [N, K]
        g (np.ndarray): GWAS gating vector [K]
        epoch (int): Current epoch number
        sample (str): Sample name
        fig_dir (str or Path): Directory to save the plot
    """
    # Dot product (matrix multiplication)
    theta_g = theta @ g  # [N, K] @ [K] = [N]
    u_g = u @ g  # [N, K] @ [K] = [N]
    
    # Set figure dimensions
    width, height, dpi = 16, 8, 300
    
    # Estimate point size based on figure dimensions
    n_points = coords.shape[0]
    total_pixel_area = (width/2) * height * dpi**2  # divide by 2 for each subplot
    avg_pixel_area_per_point = total_pixel_area / n_points
    avg_point_area_pt2 = avg_pixel_area_per_point / (dpi/72)**2
    s = avg_point_area_pt2 * 0.2
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(width, height))
    
    # Plot theta@g
    ax1.set_aspect('equal', adjustable='box')
    scatter1 = ax1.scatter(coords[:, 0], coords[:, 1], c=theta_g, cmap='viridis', s=s)
    ax1.set_title(f"θ @ g - {sample} (Epoch {epoch})")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    plt.colorbar(scatter1, ax=ax1, label='θ @ g')
    
    # Plot u@g
    ax2.set_aspect('equal', adjustable='box')
    scatter2 = ax2.scatter(coords[:, 0], coords[:, 1], c=u_g, cmap='viridis', s=s)
    ax2.set_title(f"u @ g - {sample} (Epoch {epoch})")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    plt.colorbar(scatter2, ax=ax2, label='u @ g')
    
    plt.tight_layout()
    
    out = Path(fig_dir) / f"{sample}.png"
    fig.savefig(out, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
