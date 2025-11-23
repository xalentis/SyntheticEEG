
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
import mne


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
OUTPUT_SYNTHETIC_AGG = "Synthetic_Aggregated_Stress.csv"
N_SYNTHETIC_SAMPLES = 70
SYNTHESIS_CORR_THRESHOLD = (0.2) # min correlation between pairs to use for interpolation
SYNTHESIS_NOISE_LEVEL = 0.05  # multiplier for gaussian noise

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


def generate_synthetic_sample(s1: np.ndarray, s2: np.ndarray, noise_level: float) -> np.ndarray:
    interpolation_factor = np.random.uniform(0.3, 0.7)
    new_sample = s1 + (s2 - s1) * interpolation_factor

    # add gaussian noise scaled by feature's std dev
    noise = (
        np.random.normal(0, 1, new_sample.shape)
        * np.std(np.vstack((s1, s2)), axis=0)
        * noise_level
    )
    synthetic_sample = new_sample + noise
    return synthetic_sample


def create_synthetic_dataset(original_df: pd.DataFrame, n_samples: int) -> pd.DataFrame:
    features_df = original_df.drop(columns="Stress")
    scaler = StandardScaler().fit(features_df)
    features_norm = scaler.transform(features_df)
    corr_matrix = np.corrcoef(features_norm)
    np.fill_diagonal(corr_matrix, 0)
    highly_corr_pairs = np.argwhere(corr_matrix > SYNTHESIS_CORR_THRESHOLD)
    
    if len(highly_corr_pairs) == 0:
        print(f"Warning: No pairs found with correlation > "
              f"{SYNTHESIS_CORR_THRESHOLD}. Lowering threshold to 0.5")
        highly_corr_pairs = np.argwhere(corr_matrix > 0.5)
        if len(highly_corr_pairs) == 0:
            raise ValueError("Could not find any correlated pairs to synthesize from.")

    synthetic_samples = []
    synthetic_labels = []
    
    for _ in range(n_samples):
        # pick a random correlated pair
        idx1, idx2 = highly_corr_pairs[np.random.randint(len(highly_corr_pairs))]
        
        sample1 = features_norm[idx1]
        sample2 = features_norm[idx2]
        
        # synthesize new feature vector
        new_norm_sample = generate_synthetic_sample(
            sample1, sample2, SYNTHESIS_NOISE_LEVEL
        )
        synthetic_samples.append(new_norm_sample)
        label1 = original_df.iloc[idx1]["Stress"]
        label2 = original_df.iloc[idx2]["Stress"]
        new_label = label1 if np.random.rand() > 0.5 else label2
        synthetic_labels.append(new_label)

    synthetic_features = scaler.inverse_transform(np.array(synthetic_samples))
    synthetic_df = pd.DataFrame(
        synthetic_features, columns=features_df.columns
    )
    synthetic_df["Stress"] = synthetic_labels
    return synthetic_df


def plot_distribution_comparison(original_df: pd.DataFrame, synthetic_df: pd.DataFrame):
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
        "Distribution Comparison: Original vs. Synthetic Features (Stress)",
        fontsize=16,
        fontweight="bold",
        color="black",
        y=1.03,
    )
    plt.savefig("distribution_comparison.png", dpi=300, bbox_inches="tight")


def compare_correlation_matrices(original_df: pd.DataFrame, synthetic_df: pd.DataFrame):
    def get_matrix_similarity(df1, df2, description):
        c1 = df1.corr(method="spearman")
        c2 = df2.corr(method="spearman")
        c2 = c2.reindex(index=c1.index, columns=c1.columns)
        inds = np.triu_indices_from(c1, k=1)
        vec1 = c1.values[inds]
        vec2 = c2.values[inds]
        
        if len(vec1) > 1:
            r, p = pearsonr(vec1, vec2)
            diff_norm = norm(c1 - c2, "fro")
            return {
                "Subset": description,
                "Matrix Correlation (r)": round(r, 4),
                "P-Value": round(p, 4),
                "Frobenius Diff": round(diff_norm, 4),
                "N_Features": c1.shape[0]
            }
        return None

    metrics = []
    metrics.append(get_matrix_similarity(
        original_df.drop(columns=["Stress"]), 
        synthetic_df.drop(columns=["Stress"]), 
        "Overall Dataset"
    ))

    classes = original_df["Stress"].unique()
    for cls in classes:
        sub_orig = original_df[original_df["Stress"] == cls].drop(columns=["Stress"])
        sub_synth = synthetic_df[synthetic_df["Stress"] == cls].drop(columns=["Stress"])
        
        metrics.append(get_matrix_similarity(
            sub_orig, 
            sub_synth, 
            f"Class: {cls}"
        ))

    all_cols = [c for c in original_df.columns if c != "Stress"]
    bands = sorted(list(set([c.split()[0] for c in all_cols])))
    
    for band in bands:
        band_cols = [c for c in all_cols if c.startswith(band)]
        
        if len(band_cols) > 1:
            metrics.append(get_matrix_similarity(
                original_df[band_cols], 
                synthetic_df[band_cols], 
                f"Band: {band}"
            ))

    metrics_df = pd.DataFrame([m for m in metrics if m is not None])
    print("QUANTITATIVE EVALUATION OF SYNTHETIC DATA FIDELITY")
    print("Metric: Pearson correlation between Original vs Synthetic correlation matrices")
    print(metrics_df.to_string(index=False))

    metrics_df.to_csv("correlation_similarity_metrics.csv", index=False)
    cm_orig = original_df.drop(columns=["Stress"]).corr(method="spearman")
    cm_synth = synthetic_df.drop(columns=["Stress"]).corr(method="spearman")
    cm_synth = cm_synth.reindex(index=cm_orig.index, columns=cm_orig.columns)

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
    axes[0].set_title("Original Data Correlation", fontweight="bold", color="black")
    sns.heatmap(
        cm_synth, 
        ax=axes[1], 
        cbar_ax=axes[2], 
        cbar=True,        
        **common_params
    )
    
    axes[1].set_title("Synthetic Data Correlation", fontweight="bold", color="black")
    plt.suptitle(f"Correlation Matrix Comparison\nGlobal Matrix Correlation: r={metrics[0]['Matrix Correlation (r)']}", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig("correlation_comparison.png", dpi=300, bbox_inches="tight")


def plot_topomap_comparison(original_df: pd.DataFrame, synthetic_df: pd.DataFrame):
    region_map = {
        "Frontal": "Fz",
        "Central": "Cz",
        "Parietal": "Pz",
        "Occipital": "Oz"
    }

    ch_names = list(region_map.values())
    sfreq = 1000  # Dummy sampling freq, irrelevant for plotting topography
    info = mne.create_info(ch_names, sfreq, ch_types="eeg")
    montage = mne.channels.make_standard_montage("standard_1020")
    info.set_montage(montage)
    features = [c for c in original_df.columns if c != "Stress"]
    bands = sorted(list(set([f.split()[0] for f in features])))
    n_bands = len(bands)
    fig, axes = plt.subplots(2, n_bands, figsize=(3 * n_bands, 6))
    plt.suptitle("Topographic Power Distribution: Original vs. Synthetic", 
                 fontsize=16, fontweight="bold", y=1.05)
    
    for i, band in enumerate(bands):
        band_cols = [c for c in original_df.columns if c.startswith(band)]
        orig_vals = []
        synth_vals = []
        
        for region, ch_name in region_map.items():
            col_name = f"{band} {region}"
            if col_name in original_df.columns:
                orig_vals.append(original_df[col_name].mean())
                synth_vals.append(synthetic_df[col_name].mean())
            else:
                print(f"Warning: Column {col_name} not found.")
                orig_vals.append(0)
                synth_vals.append(0)
        
        orig_data = np.array(orig_vals)
        synth_data = np.array(synth_vals)
        vmin = min(orig_data.min(), synth_data.min())
        vmax = max(orig_data.max(), synth_data.max())
        ax_orig = axes[0, i]
        im_orig, _ = mne.viz.plot_topomap(
            orig_data, 
            info, 
            axes=ax_orig, 
            show=False, 
            vlim=(vmin, vmax),
            cmap="RdBu_r",
            contours=0,
            sensors=True
        )
        ax_orig.set_title(f"Original: {band}", fontweight="bold")
        
        ax_synth = axes[1, i]
        im_synth, _ = mne.viz.plot_topomap(
            synth_data, 
            info, 
            axes=ax_synth, 
            show=False, 
            vlim=(vmin, vmax),
            cmap="RdBu_r",
            contours=0,
            sensors=True
        )
        ax_synth.set_title(f"Synthetic: {band}", fontweight="bold")


    plt.tight_layout()
    plt.savefig("topographic_comparison.png", dpi=300, bbox_inches="tight")


def perform_dimensionality_analysis(original_df: pd.DataFrame, synthetic_df: pd.DataFrame):
    def get_pca_stats(df, name):
        features = df.drop(columns=[c for c in df.columns if c in ["Stress", "Condition", "Label"]])
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        pca = PCA(n_components=None, random_state=42)
        pca.fit(features_scaled)
        
        eigenvals = pca.explained_variance_
        pr = (np.sum(eigenvals) ** 2) / np.sum(eigenvals**2)
        cumsum = np.cumsum(pca.explained_variance_ratio_)
        d90 = np.argmax(cumsum >= 0.90) + 1
        
        print(f"--- {name} Dimensionality ---")
        print(f"  Effective Dimensionality (PR): {pr:.2f}")
        print(f"  Components for 90% Variance: {d90} / {features.shape[1]}")
        return eigenvals, pr

    eig_orig, pr_orig = get_pca_stats(original_df, "Original Data")
    eig_synth, pr_synth = get_pca_stats(synthetic_df, "Synthetic Data")
    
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
    plt.savefig("dimensionality_analysis.png", dpi=300, bbox_inches="tight")


def run_statistical_tests(original_df: pd.DataFrame, synthetic_df: pd.DataFrame):
    features_orig = original_df.drop(columns="Stress")
    features_synth = synthetic_df.drop(columns="Stress")
    
    combined_features = pd.concat([features_orig, features_synth], ignore_index=True)
    groups = (
        ["Original"] * len(features_orig)
        + ["Synthetic"] * len(features_synth)
    )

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

    try:
        condensed_dm = pdist(combined_features, metric="euclidean")
        full_dm = squareform(condensed_dm)
        dm = skbio.stats.distance.DistanceMatrix(full_dm)

    except Exception as e:
        print("Skipping PERMANOVA test.")
        return
    try:
        permanova_result = skbio.stats.distance.permanova(
            dm, groups, permutations=999
        )
        print(permanova_result)
    except Exception as e:
        print(f"Failed to run PERMANOVA: {e}")


def run_classification_analysis(original_df: pd.DataFrame, synthetic_df: pd.DataFrame):
    original_df["Group"] = 0  # real
    synthetic_df["Group"] = 1  # synthetic
    combined_df = pd.concat([original_df, synthetic_df], ignore_index=True)
    X = combined_df.drop(columns=["Stress", "Group"])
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
        print(f"  Accuracy: {acc:.3f} "f"(Chance level is ~{1 - y_test.mean():.3f})")
        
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
    plt.savefig("classification_analysis.png", dpi=300, bbox_inches="tight")


def main():
    original_agg_df = load_and_aggregate_data(INPUT_FILE)
    if original_agg_df.empty:
        return
    n_samples_stress = N_SYNTHETIC_SAMPLES
    synthetic_agg_df = create_synthetic_dataset(original_agg_df, n_samples=n_samples_stress)
    original_agg_df.to_csv(OUTPUT_ORIGINAL_AGG, index=False)
    synthetic_agg_df.to_csv(OUTPUT_SYNTHETIC_AGG, index=False)

    plot_topomap_comparison(original_agg_df, synthetic_agg_df)
    plot_distribution_comparison(original_agg_df, synthetic_agg_df)
    compare_correlation_matrices(original_agg_df, synthetic_agg_df)
    perform_dimensionality_analysis(original_agg_df, synthetic_agg_df)
    run_statistical_tests(original_agg_df, synthetic_agg_df)
    run_classification_analysis(original_agg_df, synthetic_agg_df)
    plt.show()


if __name__ == "__main__":
    main()
