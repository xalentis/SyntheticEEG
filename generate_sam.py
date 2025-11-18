import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve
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
INPUT_FILE = "EEG_Dataset_SAM.csv"
OUTPUT_ORIGINAL_AGG = "Original_Aggregated_SAM.csv"
OUTPUT_SYNTHETIC_AGG = "Synthetic_Aggregated_SAM.csv"
FILE_SUFFIX = "SAM"

N_SYNTHETIC_SAMPLES = 70
RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 8,
    "min_samples_split": 5,
    "random_state": 42,
}
LDA_PARAMS = {"solver": "lsqr", "shrinkage": "auto"}


def load_and_aggregate_data(filepath: str) -> pd.DataFrame:
    try:
        data = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: Input file not found at {filepath}")
        return pd.DataFrame()

    if "Subject" in data.columns:
        data = data.drop(columns=["Subject"])
    if "Index" in data.columns:
        data = data.drop(columns=["Index"])

    regions = {
        "Frontal": ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"],
        "Central": ["C3", "C4", "Cz"],
        "Parietal": ["P3", "P4", "P7", "P8", "Pz"],
        "Occipital": ["O1", "O2"],
        "Temporal": ["T7", "T8"],
    }
    bands = ["Alpha", "Beta", "Delta", "Theta", "Gamma"]
    
    agg_df = pd.DataFrame()
    for band in bands:
        for region_name, region_channels in regions.items():
            cols = [f"{band}{ch}" for ch in region_channels]
            agg_df[f"{band} {region_name}"] = data[cols].mean(axis=1)

    agg_df["Stress"] = data["Stress"]
    agg_df["Trial"] = data["Trial"]
    
    tasks = ["Relax", "Mirror image", "Arithmetic", "Stroop"]
    for task in tasks:
        agg_df[task] = (data["Task"] == task).astype(int)
    return agg_df


def create_synthetic_dataset(original_df: pd.DataFrame, n_samples: int, task_cols: list) -> pd.DataFrame:
    original_data = original_df.values
    mean_vector = np.mean(original_data, axis=0)
    cov_matrix = np.cov(original_data, rowvar=False)

    jitter = 1e-6 * np.eye(cov_matrix.shape[0])
    cov_matrix_jittered = cov_matrix + jitter

    synthetic_data = np.random.multivariate_normal(mean_vector, cov_matrix_jittered, n_samples)
    synthetic_df = pd.DataFrame(synthetic_data, columns=original_df.columns)
    synthetic_df['Stress'] = synthetic_df['Stress'].clip(lower=0)
    synthetic_df['Trial'] = synthetic_df['Trial'].round().clip(lower=1, upper=3).astype(int)

    task_values = synthetic_df[task_cols].values
    argmax_indices = np.argmax(task_values, axis=1)
    processed_tasks = np.zeros_like(task_values)
    processed_tasks[np.arange(len(task_values)), argmax_indices] = 1
    synthetic_df[task_cols] = processed_tasks.astype(int)
    return synthetic_df


def plot_distribution_comparison(original_df: pd.DataFrame, synthetic_df: pd.DataFrame, label_cols: list):
    features = [f for f in original_df.columns if f not in label_cols]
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
            ax=ax, color=COLOR_ORIGINAL, label="Original (SAM)", fill=True, alpha=0.6,
        )
        sns.kdeplot(
            synthetic_combined,
            ax=ax, color=COLOR_SYNTHETIC, label="Synthetic", fill=True, alpha=0.6,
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
        f"Distribution Comparison: Original vs. Synthetic Features ({FILE_SUFFIX})",
        fontsize=16, fontweight="bold", color="black", y=1.03,
    )
    plt.savefig(f"distribution_comparison_{FILE_SUFFIX}.png", dpi=300, bbox_inches="tight")


def compare_correlation_matrices(original_df: pd.DataFrame, synthetic_df: pd.DataFrame):
    cm_orig = original_df.corr(method="spearman")
    cm_synth = synthetic_df.corr(method="spearman")

    # frobenius norm of the difference
    diff_norm = norm(cm_orig - cm_synth, "fro")
    print(f"  Frobenius Norm of Difference Matrix: {diff_norm:.4f}")

    # pearson correlation of the flattened upper triangles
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
        "annot": False,
        "cmap": "RdBu_r",  
        "vmin": -1,
        "vmax": 1,
        "linewidths": 0.5,
        "linecolor": "white",
    }

    sns.heatmap(cm_orig, ax=axes[0], cbar=False, **common_params)
    axes[0].set_title("Original Data Correlation (SAM)", fontweight="bold", color="black")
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
    plt.savefig("correlation_comparison.png", dpi=300, bbox_inches="tight")


def perform_dimensionality_analysis(original_df: pd.DataFrame, synthetic_df: pd.DataFrame, label_cols: list):
    
    def get_pca_analysis(df, title):
        features = df.drop(columns=label_cols)
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features.fillna(0))
        pca = PCA(n_components=None, random_state=42)
        pca.fit(features_scaled)
        eigenvals = pca.explained_variance_
        pr = (np.sum(eigenvals) ** 2) / np.sum(eigenvals**2)
        print(f"  {title} - Effective Dimensionality (PR): {pr:.2f} (out of {len(eigenvals)})")
        return eigenvals, pr

    eig_orig, pr_orig = get_pca_analysis(original_df, "Original Data")
    eig_synth, pr_synth = get_pca_analysis(synthetic_df, "Synthetic Data")
    plt.figure(figsize=(8, 5))
    ax = plt.gca()
    ax.plot(
        range(1, len(eig_orig) + 1), eig_orig, "o-",
        label=f"Original (PR = {pr_orig:.2f})", color=COLOR_ORIGINAL,
    )
    ax.plot(
        range(1, len(eig_synth) + 1), eig_synth, "s--",
        label=f"Synthetic (PR = {pr_synth:.2f})", color=COLOR_SYNTHETIC,
    )
    ax.set_title(f"PCA Eigenspectrum Comparison ({FILE_SUFFIX})", fontweight="bold", color="black")
    ax.set_xlabel("Principal Component", fontweight="bold", color="black")
    ax.set_ylabel("Eigenvalue (Variance Explained)", fontweight="bold", color="black")
    ax.set_yscale("log")
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.legend(
        loc="upper right", bbox_to_anchor=(1.35, 1), title="Dataset",
        title_fontproperties={"weight": "bold"}, frameon=False,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.savefig(f"dimensionality_analysis_{FILE_SUFFIX}.png", dpi=300, bbox_inches="tight")


def run_statistical_tests(original_df: pd.DataFrame, synthetic_df: pd.DataFrame, label_cols: list):
    features_orig = original_df.drop(columns=label_cols)
    features_synth = synthetic_df.drop(columns=label_cols)
    combined_features = pd.concat([features_orig, features_synth], ignore_index=True).fillna(0)
    groups = ["Original"] * len(features_orig) + ["Synthetic"] * len(features_synth)

    if combined_features.shape[0] <= combined_features.shape[1]:
        test_data = combined_features.iloc[:, :combined_features.shape[0]-1]
    else:
        test_data = combined_features
        
    royston_test = pingouin.multivariate_normality(test_data, alpha=0.05)
    print(f"Royston Test p-value: {royston_test.pval:.2e}")
    if not royston_test.normal:
        print("Data is NOT multivariate normal. PERMANOVA is appropriate.")
    else:
        print("Data is multivariate normal.")

    try:
        condensed_dm = pdist(combined_features, metric="euclidean")
        full_dm = squareform(condensed_dm)
        dm = skbio.stats.distance.DistanceMatrix(full_dm)
    except Exception as e:
        print(f"Failed to create DistanceMatrix: {e}")
        print("Skipping PERMANOVA test.")
        return
    try:
        permanova_result = skbio.stats.distance.permanova(dm, groups, permutations=999)
        print(permanova_result)
    except Exception as e:
        print(f"Failed to run PERMANOVA: {e}")


def run_classification_analysis(original_df: pd.DataFrame, synthetic_df: pd.DataFrame, label_cols: list):
    original_df["Group"] = 0  # real
    synthetic_df["Group"] = 1  # synthetic
    combined_df = pd.concat([original_df, synthetic_df], ignore_index=True)
    X = combined_df.drop(columns=label_cols + ["Group"])
    y = combined_df["Group"]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.fillna(0))
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.3, random_state=42, stratify=y
    )
    
    models = {
        "Random Forest": RandomForestClassifier(**RF_PARAMS),
        "LDA (Shrinkage)": LinearDiscriminantAnalysis(**LDA_PARAMS),
    }
    fig, axes = plt.subplots(len(models), 3, figsize=(18, len(models) * 5.5))
    fig.suptitle(
        f"Classifier Performance: Real vs. Synthetic ({FILE_SUFFIX})",
        fontsize=16, y=1.03,
    )

    for i, (name, model) in enumerate(models.items()):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, y_pred)
        print(f"Model: {name}")
        print(f"Accuracy: {acc:.3f} (Chance level is ~{1 - y_test.mean():.3f})")
        
        ax_cm = axes[i, 0]
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(
            cm, annot=True, fmt="d", cmap=CMAP_BLUE, ax=ax_cm, cbar=False,
            annot_kws={"size": 14, "weight": "bold", "color": "black"},
        )
        ax_cm.set_title(f"{name}\nConfusion Matrix", fontweight="bold", color="black")
        ax_cm.set_xlabel("Predicted Label", fontweight="bold", color="black")
        ax_cm.set_ylabel("True Label", fontweight="bold", color="black")
        
        ax_roc = axes[i, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        ax_roc.plot(
            fpr, tpr, color=COLOR_ORIGINAL, lw=2, label=f"ROC curve (AUC = {roc_auc:.2f})",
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
    plt.savefig(f"classification_analysis_{FILE_SUFFIX}.png", dpi=300, bbox_inches="tight")


def main():
    tasks = ['Relax', 'Mirror image', 'Arithmetic', 'Stroop']
    continuous_labels = ['Stress']
    categorical_labels = ['Trial'] + tasks
    all_label_cols = continuous_labels + categorical_labels

    original_agg_df = load_and_aggregate_data(INPUT_FILE)
    if original_agg_df.empty:
        return
    
    synthetic_agg_df = create_synthetic_dataset(
        original_agg_df, 
        n_samples=N_SYNTHETIC_SAMPLES,
        task_cols=tasks
    )
    
    original_agg_df.to_csv(OUTPUT_ORIGINAL_AGG, index=False)
    synthetic_agg_df.to_csv(OUTPUT_SYNTHETIC_AGG, index=False)
    plot_distribution_comparison(original_agg_df, synthetic_agg_df, all_label_cols)
    compare_correlation_matrices(original_agg_df, synthetic_agg_df)
    perform_dimensionality_analysis(original_agg_df, synthetic_agg_df, all_label_cols)
    run_statistical_tests(original_agg_df, synthetic_agg_df, all_label_cols)
    run_classification_analysis(original_agg_df, synthetic_agg_df, all_label_cols)
    plt.show()


if __name__ == "__main__":
    main()