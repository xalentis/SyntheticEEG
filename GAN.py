import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
)
from sklearn.decomposition import PCA
from scipy.stats import pearsonr
from numpy.linalg import norm
import pingouin
import skbio.stats.distance
from scipy.spatial.distance import pdist, squareform

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.weight"] = "bold"
plt.rcParams["axes.labelweight"] = "bold"
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["xtick.labelsize"] = 10
plt.rcParams["ytick.labelsize"] = 10
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["legend.fontsize"] = 10
plt.rcParams["axes.edgecolor"] = "black"
plt.rcParams["text.color"] = "black"
plt.rcParams["axes.labelcolor"] = "black"
plt.rcParams["xtick.color"] = "black"
plt.rcParams["ytick.color"] = "black"

COLOR_ORIGINAL = "blue"
COLOR_SYNTHETIC = "deepskyblue"
CMAP_BLUE = "Blues"
INPUT_FILE = "Original_Dataset_Stress.csv"
OUTPUT_ORIGINAL_AGG = "Original_Aggregated_Stress.csv"
OUTPUT_SYNTHETIC_AGG = "Synthetic_Aggregated_Stress_GAN.csv"
N_SYNTHETIC_SAMPLES = 70
EPOCHS = 50
LATENT_DIM = 16

RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 8,
    "min_samples_split": 5,
    "random_state": 42,
}
LDA_PARAMS = {"solver": "lsqr", "shrinkage": "auto"}


class Generator(nn.Module):
    def __init__(self, latent_dim, output_dim):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )
    
    def forward(self, z):
        return self.model(z)


class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.model(x)


def load_and_aggregate_data(filepath: str) -> pd.DataFrame:
    try:
        data = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: Input file not found at {filepath}")
        return pd.DataFrame()

    if "Condition" in data.columns:
        data = data.rename(columns={"Condition": "Stress"})

    agg_df = pd.DataFrame()
    agg_df["Stress"] = data["Stress"]

    regions = ["Frontal", "Central", "Parietal", "Occipital"]
    bands = ["Alpha", "Beta", "Delta", "Theta", "Gamma"]

    for region in regions:
        for band in bands:
            cols = [
                c
                for c in data.columns
                if c.startswith(band) and region in c
            ]
            if not cols:
                if region == "Frontal":
                    cols = [
                        c
                        for c in data.columns
                        if c.startswith(band) and ("Fp" in c or "F" in c)
                    ]
                elif region == "Central":
                    cols = [
                        c
                        for c in data.columns
                        if c.startswith(band) and "C" in c
                    ]
                elif region == "Parietal":
                    cols = [
                        c
                        for c in data.columns
                        if c.startswith(band) and "P" in c
                    ]
                elif region == "Occipital":
                    cols = [
                        c
                        for c in data.columns
                        if c.startswith(band) and "O" in c
                    ]

            if cols:
                agg_df[f"{band} {region}"] = data[cols].mean(axis=1)
    return agg_df


def create_synthetic_dataset_gan(original_df: pd.DataFrame, n_samples: int) -> pd.DataFrame:
    features_df = original_df.drop(columns="Stress")
    labels_s = original_df["Stress"]

    scaler = StandardScaler().fit(features_df)
    data_scaled = scaler.transform(features_df)

    data_tensor = torch.tensor(data_scaled, dtype=torch.float32)
    labels_tensor = torch.tensor(labels_s.values, dtype=torch.float32).unsqueeze(1)
    dataset = TensorDataset(data_tensor, labels_tensor)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    input_dim = data_tensor.shape[1]
    generator = Generator(LATENT_DIM, input_dim)
    discriminator = Discriminator(input_dim)
    
    optimizer_G = optim.Adam(generator.parameters(), lr=1e-3)
    optimizer_D = optim.Adam(discriminator.parameters(), lr=1e-3)
    criterion = nn.BCELoss()
    
    generator.train()
    discriminator.train()
    
    for epoch in range(EPOCHS):
        for real_data, _ in dataloader:
            batch_size = real_data.size(0)
            
            optimizer_D.zero_grad()
            real_labels = torch.ones(batch_size, 1)
            fake_labels = torch.zeros(batch_size, 1)
            real_loss = criterion(discriminator(real_data), real_labels)
            z = torch.randn(batch_size, LATENT_DIM)
            fake_data = generator(z)
            fake_loss = criterion(discriminator(fake_data.detach()), fake_labels)
            d_loss = real_loss + fake_loss
            d_loss.backward()
            optimizer_D.step()
            optimizer_G.zero_grad()
            g_loss = criterion(discriminator(fake_data), real_labels)
            g_loss.backward()
            optimizer_G.step()
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS}, D Loss: {d_loss.item():.4f}, G Loss: {g_loss.item():.4f}")

    generator.eval()
    with torch.no_grad():
        z = torch.randn(n_samples, LATENT_DIM)
        synthetic_data_scaled = generator(z).numpy()

    synthetic_features = scaler.inverse_transform(synthetic_data_scaled)
    synthetic_df = pd.DataFrame(
        synthetic_features, columns=features_df.columns
    )

    synthetic_labels = labels_s.sample(
        n_samples, replace=True, random_state=42
    ).values
    synthetic_df["Stress"] = synthetic_labels
    
    return synthetic_df


def plot_distribution_comparison(
    original_df: pd.DataFrame, synthetic_df: pd.DataFrame, suffix: str = ""
):
    features = [f for f in original_df.columns if f != "Stress"]
    regions = ["Frontal", "Central", "Parietal", "Occipital", "Temporal"]
    region_features = {region: [] for region in regions}
    
    for feature in features:
        for region in regions:
            if region in feature:
                region_features[region].append(feature)
                break
    
    available_regions = [r for r in regions if region_features[r]]
    n_regions = len(available_regions)
    n_cols = 2
    n_rows = int(np.ceil(n_regions / n_cols))
    
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(n_cols * 6, n_rows * 4.5), tight_layout=True
    )
    if n_regions == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i, region in enumerate(available_regions):
        ax = axes[i]
        
        original_combined = original_df[region_features[region]].mean(axis=1)
        synthetic_combined = synthetic_df[region_features[region]].mean(axis=1)
        
        sns.kdeplot(
            original_combined,
            ax=ax,
            color=COLOR_ORIGINAL,
            label="Original",
            fill=True,
            alpha=0.6,
        )
        sns.kdeplot(
            synthetic_combined,
            ax=ax,
            color=COLOR_SYNTHETIC,
            label="Synthetic",
            fill=True,
            alpha=0.6,
        )
        
        ax.set_title(f"{region} Region", fontweight="bold", color="black")
        ax.set_xlabel("Value", fontweight="bold", color="black")
        ax.set_ylabel("Density", fontweight="bold", color="black")
        ax.grid(axis="y", linestyle="--", alpha=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper right", frameon=False)

    for i in range(n_regions, len(axes)):
        axes[i].axis("off")

    fig.suptitle(
        "Distribution Comparison: Original vs. Synthetic Features (GAN)",
        fontsize=16,
        fontweight="bold",
        color="black",
        y=1.03,
    )
    plt.savefig(f"distribution_comparison{suffix}.png", dpi=300, bbox_inches="tight")


def compare_correlation_matrices(
    original_df: pd.DataFrame, synthetic_df: pd.DataFrame, suffix: str = ""
):
    cm_orig = original_df.drop(columns="Stress").corr(method="spearman")
    cm_synth = synthetic_df.drop(columns="Stress").corr(method="spearman")
    diff_norm = norm(cm_orig - cm_synth, "fro")
    print(f"  Frobenius Norm of Difference Matrix: {diff_norm:.4f}")
    orig_flat = cm_orig.values[np.triu_indices_from(cm_orig, k=1)]
    synth_flat = cm_synth.values[np.triu_indices_from(cm_synth, k=1)]
    matrix_corr, p_val = pearsonr(orig_flat, synth_flat)
    print(f"  Pearson r of flattened matrices: {matrix_corr:.4f} (p={p_val:.2e})")

    fig, axes = plt.subplots(
        1, 
        3,  
        figsize=(19, 8), 
        gridspec_kw={'width_ratios': [1, 1, 0.05]} 
    )
    
    common_params = {
        "annot": True,
        "fmt": ".1f",
        "cmap": "RdBu_r",  
        "vmin": -1,
        "vmax": 1,
        "annot_kws": {"size": 8, "weight": "bold", "color": "black"},
        "linewidths": 0.5,
        "linecolor": "white",
    }

    sns.heatmap(cm_orig, ax=axes[0], cbar=False, **common_params)
    axes[0].set_title("Original Data Correlation", fontweight="bold", color="black")
    sns.heatmap(
        cm_synth, 
        ax=axes[1], 
        cbar_ax=axes[2], 
        cbar=True,        
        **common_params
    )
    
    axes[1].set_title("Synthetic Data Correlation", fontweight="bold", color="black")
    plt.suptitle("Spearman Correlation Matrix Comparison", fontsize=16, y=1.0)
    plt.tight_layout()
    plt.savefig(f"correlation_comparison{suffix}.png", dpi=300, bbox_inches="tight")


def perform_dimensionality_analysis(
    original_df: pd.DataFrame, synthetic_df: pd.DataFrame, suffix: str = ""
):
    def get_pca_analysis(df, title):
        features = df.drop(columns="Stress")
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        pca = PCA(n_components=None, random_state=42)
        pca.fit(features_scaled)
        eigenvals = pca.explained_variance_
        pr = (np.sum(eigenvals) ** 2) / np.sum(eigenvals**2)
        return eigenvals, pr

    eig_orig, pr_orig = get_pca_analysis(original_df, "Original Data")
    eig_synth, pr_synth = get_pca_analysis(synthetic_df, "Synthetic Data")
    print(f"  Participation Ratio (Original): {pr_orig:.2f}")
    print(f"  Participation Ratio (Synthetic): {pr_synth:.2f}")

    plt.figure(figsize=(8, 5))
    ax = plt.gca()
    ax.plot(
        range(1, len(eig_orig) + 1),
        eig_orig,
        "o-",
        label=f"Original (PR = {pr_orig:.2f})",
        color=COLOR_ORIGINAL,
    )
    ax.plot(
        range(1, len(eig_synth) + 1),
        eig_synth,
        "s--",
        label=f"Synthetic (PR = {pr_synth:.2f})",
        color=COLOR_SYNTHETIC,
    )
    
    ax.set_title("PCA Eigenspectrum Comparison", fontweight="bold", color="black")
    ax.set_xlabel("Principal Component", fontweight="bold", color="black")
    ax.set_ylabel("Eigenvalue (Variance Explained)", fontweight="bold", color="black")
    ax.set_yscale("log")
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.35, 1),
        title="Dataset",
        title_fontproperties={"weight": "bold"},
        frameon=False,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.savefig(f"dimensionality_analysis{suffix}.png", dpi=300, bbox_inches="tight")


def run_statistical_tests(original_df: pd.DataFrame, synthetic_df: pd.DataFrame):
    features_orig = original_df.drop(columns="Stress")
    features_synth = synthetic_df.drop(columns="Stress")
    
    combined_features = pd.concat([features_orig, features_synth], ignore_index=True)
    groups = (
        ["Original"] * len(features_orig)
        + ["Synthetic"] * len(features_synth)
    )

    # Royston
    if combined_features.shape[0] <= combined_features.shape[1]:
        print("  Warning: n_samples <= n_features. Subsetting features for Royston test.")
        test_data = combined_features.iloc[:, :combined_features.shape[0]-1]
    else:
        test_data = combined_features
        
    royston_test = pingouin.multivariate_normality(test_data, alpha=0.05)
    print(f"  Royston Test p-value: {royston_test.pval:.2e}")
    if not royston_test.normal:
        print("  Data is NOT multivariate normal. PERMANOVA is appropriate.")
    else:
        print("  Data is multivariate normal.")

    # PERMANOVA
    try:
        condensed_dm = pdist(combined_features, metric="euclidean")
        full_dm = squareform(condensed_dm)
        dm = skbio.stats.distance.DistanceMatrix(full_dm)

    except Exception as e:
        print(f"  Skipping PERMANOVA test (Distance matrix error: {e})")
        return
    try:
        permanova_result = skbio.stats.distance.permanova(
            dm, groups, permutations=999
        )
        print("  PERMANOVA Result:")
        print(permanova_result)
    except Exception as e:
        print(f"  Failed to run PERMANOVA: {e}")


def run_classification_analysis(
    original_df: pd.DataFrame, synthetic_df: pd.DataFrame, suffix: str = ""
):
    original_df["Group"] = 0  # real
    synthetic_df["Group"] = 1  # synthetic
    combined_df = pd.concat([original_df, synthetic_df], ignore_index=True)
    
    if "Stress" in combined_df.columns:
        X = combined_df.drop(columns=["Stress", "Group"])
    else:
        X = combined_df.drop(columns=["Group"])
        
    y = combined_df["Group"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.3, random_state=42, stratify=y
    )
    
    models = {
        "Random Forest": RandomForestClassifier(**RF_PARAMS),
        "LDA (Shrinkage)": LinearDiscriminantAnalysis(**LDA_PARAMS),
    }
    
    fig, axes = plt.subplots(len(models), 3, figsize=(18, len(models) * 5.5))
    if len(models) == 1:
        axes = axes.reshape(1, -1)
        
    fig.suptitle(
        "Classifier Performance: Distinguishing Real (0) vs. Synthetic (1)",
        fontsize=16,
        y=1.03,
    )

    for i, (name, model) in enumerate(models.items()):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, y_pred)
        print(f"  {name} Accuracy: {acc:.3f} "f"(Chance level is ~{1 - y_test.mean():.3f})")

        ax_cm = axes[i, 0]
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=CMAP_BLUE,
            ax=ax_cm,
            cbar=False,
            annot_kws={"size": 14, "weight": "bold", "color": "black"},
        )
        ax_cm.set_title(f"{name}\nConfusion Matrix", fontweight="bold", color="black")
        ax_cm.set_xlabel("Predicted Label", fontweight="bold", color="black")
        ax_cm.set_ylabel("True Label", fontweight="bold", color="black")
        
        ax_roc = axes[i, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        
        ax_roc.plot(
            fpr,
            tpr,
            color=COLOR_ORIGINAL,
            lw=2,
            label=f"ROC curve (AUC = {roc_auc:.2f})",
        )
        ax_roc.plot([0, 1], [0, 1], color="black", lw=2, linestyle="--", label="Chance")
        ax_roc.set_xlim([0.0, 1.0])
        ax_roc.set_ylim([0.0, 1.05])
        ax_roc.set_xlabel("False Positive Rate", fontweight="bold", color="black")
        ax_roc.set_ylabel("True Positive Rate", fontweight="bold", color="black")
        ax_roc.set_title(f"{name}\nROC Curve", fontweight="bold", color="black")
        ax_roc.legend(loc="lower right", frameon=False)
        ax_roc.spines["top"].set_visible(False)
        ax_roc.spines["right"].set_visible(False)
        
        ax_pr = axes[i, 2]
        precision, recall, _ = precision_recall_curve(y_test, y_proba)
        ax_pr.plot(recall, precision, color=COLOR_ORIGINAL, lw=2, label="PR Curve")
        ax_pr.set_xlabel("Recall", fontweight="bold", color="black")
        ax_pr.set_ylabel("Precision", fontweight="bold", color="black")
        ax_pr.set_title(f"{name}\nPrecision-Recall Curve", fontweight="bold", color="black")
        ax_pr.legend(loc="lower left", frameon=False)
        ax_pr.spines["top"].set_visible(False)
        ax_pr.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(f"classification_analysis{suffix}.png", dpi=300, bbox_inches="tight")


def main():
    original_agg_df = load_and_aggregate_data(INPUT_FILE)
    if original_agg_df.empty:
        return
        
    print(f"Generating {N_SYNTHETIC_SAMPLES} synthetic samples using GAN...")
    synthetic_agg_df = create_synthetic_dataset_gan(
        original_agg_df, n_samples=N_SYNTHETIC_SAMPLES
    )
    
    original_agg_df.to_csv(OUTPUT_ORIGINAL_AGG, index=False)
    synthetic_agg_df.to_csv(OUTPUT_SYNTHETIC_AGG, index=False)
    print(f"Original aggregated data saved to {OUTPUT_ORIGINAL_AGG}")
    print(f"Synthetic GAN data saved to {OUTPUT_SYNTHETIC_AGG}")
    suffix = "_gan"
    plot_distribution_comparison(original_agg_df, synthetic_agg_df, suffix=suffix)
    compare_correlation_matrices(original_agg_df, synthetic_agg_df, suffix=suffix)
    perform_dimensionality_analysis(original_agg_df, synthetic_agg_df, suffix=suffix)
    run_statistical_tests(original_agg_df, synthetic_agg_df)
    run_classification_analysis(original_agg_df, synthetic_agg_df, suffix=suffix)
    plt.show()


if __name__ == "__main__":
    main()