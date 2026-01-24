import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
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

N_SYNTHETIC_SAMPLES = 70
SYNTHESIS_CORR_THRESHOLD = 0.2
SYNTHESIS_NOISE_LEVEL = 0.05

RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 8,
    "min_samples_split": 5,
    "random_state": 42,
}
LDA_PARAMS = {"solver": "lsqr", "shrinkage": "auto"}


def load_and_aggregate_mw_data(filepath: str, dataset_type: str) -> pd.DataFrame:
    try:
        data = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: Input file not found at {filepath}")
        return pd.DataFrame()

    scaler = MinMaxScaler(feature_range=(0, 1))
    data["Stress"] = scaler.fit_transform(data[["Stress"]])

    regions = {
        "Frontal": ["AF3", "AF4", "F3", "F4", "F7", "F8"],
        "Central": ["FC5", "FC6"],
        "Parietal": ["P7", "P8"],
        "Occipital": ["O1", "O2"],
        "Temporal": ["T7", "T8"],
    }
    bands = ["Alpha", "Beta", "Delta", "Theta", "Gamma"]
    
    agg_df = pd.DataFrame()
    for band in bands:
        for region, channels in regions.items():
            cols = [f"{band}{ch}" for ch in channels]
            agg_df[f"{band} {region}"] = data[cols].mean(axis=1)

    if dataset_type == "MW1":
        agg_df["Score"] = data["Score"]
        agg_df["HR"] = data["HR"]
        agg_df["HRV"] = data["HRV"]
        agg_df["Stress"] = data["Stress"]
        agg_df["Low"] = (data["Test"] == 1).astype(int)
        agg_df["Medium"] = (data["Test"] == 2).astype(int)
        agg_df["High"] = (data["Test"] == 3).astype(int)
    
    elif dataset_type == "MW2":
        agg_df["Difficulty"] = data["Difficulty"]
        agg_df["HR"] = data["HR"]
        agg_df["HRV"] = data["HRV"]
        agg_df["Stress"] = data["Stress"]
        agg_df["Low"] = (data["Difficulty"] == 1).astype(int)
        agg_df["Medium"] = (data["Difficulty"] == 2).astype(int)
        agg_df["High"] = (data["Difficulty"] == 3).astype(int)

    return agg_df


def generate_synthetic_sample(s1: np.ndarray, s2: np.ndarray, noise_level: float) -> np.ndarray:
    interpolation_factor = np.random.uniform(0.3, 0.7)
    new_sample = s1 + (s2 - s1) * interpolation_factor

    noise = (
        np.random.normal(0, 1, new_sample.shape)
        * np.std(np.vstack((s1, s2)), axis=0)
        * noise_level
    )
    synthetic_sample = new_sample + noise
    return synthetic_sample


def create_synthetic_dataset(original_df: pd.DataFrame, n_samples: int, label_cols: list) -> pd.DataFrame:

    features_df = original_df.drop(columns=label_cols)
    labels_df = original_df[label_cols]
    
    scaler = StandardScaler().fit(features_df)
    features_norm = scaler.transform(features_df)
    
    corr_matrix = np.corrcoef(features_norm)
    np.fill_diagonal(corr_matrix, 0)
    highly_corr_pairs = np.argwhere(corr_matrix > SYNTHESIS_CORR_THRESHOLD)
    
    if len(highly_corr_pairs) == 0:
        print(f"Warning: No pairs found. Lowering threshold to 0.5")
        highly_corr_pairs = np.argwhere(corr_matrix > 0.5)
        if len(highly_corr_pairs) == 0:
            raise ValueError("Could not find any correlated pairs to synthesize from.")
    
    synthetic_samples = []
    synthetic_labels_list = []
    
    for _ in range(n_samples):
        idx1, idx2 = highly_corr_pairs[np.random.randint(len(highly_corr_pairs))]
        
        sample1 = features_norm[idx1]
        sample2 = features_norm[idx2]
        
        new_norm_sample = generate_synthetic_sample(
            sample1, sample2, SYNTHESIS_NOISE_LEVEL
        )
        synthetic_samples.append(new_norm_sample)
        parent_idx = idx1 if np.random.rand() > 0.5 else idx2
        synthetic_labels_list.append(labels_df.iloc[parent_idx])

    synthetic_features = scaler.inverse_transform(np.array(synthetic_samples))
    synthetic_df = pd.DataFrame(synthetic_features, columns=features_df.columns)
    synthetic_labels_df = pd.DataFrame(synthetic_labels_list).reset_index(drop=True)
    final_synthetic_df = pd.concat([synthetic_df, synthetic_labels_df], axis=1)
    return final_synthetic_df


def plot_distribution_comparison(original_df: pd.DataFrame, synthetic_df: pd.DataFrame, label_cols: list, file_suffix: str):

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
        n_rows, n_cols, figsize=(7.5, n_rows * 2.5), tight_layout=True
    )
    if n_regions == 1: 
        axes = [axes]
    else:
        axes = axes.flatten()

    for i, region in enumerate(available_regions):
        ax = axes[i]
        original_combined = original_df[region_features[region]].mean(axis=1)
        synthetic_combined = synthetic_df[region_features[region]].mean(axis=1)
        combined_data = pd.concat([original_combined, synthetic_combined]).dropna()
        q01 = combined_data.quantile(0.01)
        q99 = combined_data.quantile(0.99)
        padding = (q99 - q01) * 0.05
        xmin = q01 - padding
        xmax = q99 + padding
        
        sns.kdeplot(
            original_combined,
            ax=ax, color=COLOR_ORIGINAL, label="Original", fill=True, alpha=0.6,
            clip=(xmin, xmax)
        )
        sns.kdeplot(
            synthetic_combined,
            ax=ax, color=COLOR_SYNTHETIC, label="Synthetic", fill=True, alpha=0.6,
            clip=(xmin, xmax)
        )
        
        ax.set_title(f"{region} Region", fontweight="bold", color="black")
        ax.set_xlabel("Mean Power", fontweight="bold", color="black")
        ax.set_ylabel("Density", fontweight="bold", color="black")
        #ax.grid(axis="y", linestyle="--", alpha=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper right", frameon=False)
        ax.set_xlim(xmin, xmax)

    for i in range(n_regions, len(axes)):
        axes[i].axis("off")

    fig.suptitle(
        f"Distribution Comparison: Original vs. Synthetic Features ({file_suffix})",
        fontsize=16, fontweight="bold", color="black", y=1.03,
    )
    plt.savefig(f"distribution_comparison_{file_suffix}.png", dpi=300, bbox_inches="tight")
    print("ok")


def compare_correlation_matrices(original_df: pd.DataFrame, synthetic_df: pd.DataFrame, label_cols: list, file_suffix: str):

    cols_to_drop = [col for col in label_cols if col not in ["HR", "HRV"]]

    def get_matrix_similarity(df1, df2, description):
        c1 = df1.corr(method="spearman")
        c2 = df2.corr(method="spearman")
        
        if c1.empty or c2.empty:
            return None

        c2 = c2.reindex(index=c1.index, columns=c1.columns)
        inds = np.triu_indices_from(c1, k=1)
        vec1 = c1.values[inds]
        vec2 = c2.values[inds]
        if len(vec1) > 1:
            valid_mask = np.isfinite(vec1) & np.isfinite(vec2)
            if np.sum(valid_mask) > 1:
                r, p = pearsonr(vec1[valid_mask], vec2[valid_mask])
                diff_norm = norm(c1.fillna(0) - c2.fillna(0), "fro")
                return {
                    "Subset": description,
                    "Matrix Correlation (r)": round(r, 4),
                    "P-Value": round(p, 4),
                    "Frobenius Diff": round(diff_norm, 4),
                    "N_Features": c1.shape[0]
                }
        return None

    metrics = []
    feats_orig = original_df.drop(columns=cols_to_drop, errors='ignore')
    feats_synth = synthetic_df.drop(columns=cols_to_drop, errors='ignore')
    metrics.append(get_matrix_similarity(
        feats_orig, 
        feats_synth, 
        "Overall Dataset"
    ))
    for target_col in label_cols:
        if target_col in original_df.columns:
            unique_vals = original_df[target_col].unique()
            if len(unique_vals) < 20: 
                for cls in unique_vals:
                    # Filter data by class
                    sub_orig = original_df[original_df[target_col] == cls].drop(columns=label_cols, errors='ignore')
                    sub_synth = synthetic_df[synthetic_df[target_col] == cls].drop(columns=label_cols, errors='ignore')
                    
                    metrics.append(get_matrix_similarity(
                        sub_orig, 
                        sub_synth, 
                        f"Label: {target_col} | Class: {cls}"
                    ))

    all_feat_cols = feats_orig.columns.tolist()
    bands = sorted(list(set([c.split()[0] for c in all_feat_cols if isinstance(c, str) and " " in c])))
    
    for band in bands:
        band_cols = [c for c in all_feat_cols if c.startswith(band)]
        if len(band_cols) > 1:
            metrics.append(get_matrix_similarity(
                feats_orig[band_cols], 
                feats_synth[band_cols], 
                f"Band: {band}"
            ))
    metrics_df = pd.DataFrame([m for m in metrics if m is not None])
    
    print(f"QUANTITATIVE EVALUATION: {file_suffix}")
    print("Metric: Pearson correlation between Original vs Synthetic correlation matrices")
    if not metrics_df.empty:
        print(metrics_df.to_string(index=False))
        # Save table to CSV using the suffix
        csv_name = f"correlation_metrics_{file_suffix}.csv"
        metrics_df.to_csv(csv_name, index=False)
        print(f"\nMetrics saved to: {csv_name}")
    else:
        print("No metrics calculated.")

    cm_orig = feats_orig.corr(method="spearman")
    cm_synth = feats_synth.corr(method="spearman")
    global_r = metrics[0]['Matrix Correlation (r)'] if metrics else "N/A"
    diff_norm = norm(cm_orig - cm_synth, "fro")
    print(f"  Frobenius Norm of Difference Matrix ({file_suffix}): {diff_norm:.4f}")

    fig, axes = plt.subplots(
        1, 
        3,  
        figsize=(23, 10),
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
    axes[0].set_title(f"Original Data Correlation ({file_suffix})", fontweight="bold", color="black")
    
    sns.heatmap(
        cm_synth, 
        ax=axes[1], 
        cbar_ax=axes[2], 
        cbar=True, 
        **common_params
    )
    
    axes[1].set_title("Synthetic Data Correlation", fontweight="bold", color="black")
    plt.suptitle(
        f"Spearman Correlation Matrix Comparison ({file_suffix})\nGlobal Matrix Correlation: r={global_r}", 
        fontsize=16, 
        y=1.02
    )
    plt.tight_layout()
    plt.savefig(f"correlation_comparison_{file_suffix}.png", dpi=300, bbox_inches="tight")


def perform_dimensionality_analysis(original_df: pd.DataFrame, synthetic_df: pd.DataFrame, label_cols: list, file_suffix: str):

    def get_pca_analysis(df, title):
        features = df.drop(columns=label_cols)
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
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
    ax.set_title(f"PCA Eigenspectrum Comparison ({file_suffix})", fontweight="bold", color="black")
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
    plt.savefig(f"dimensionality_analysis_{file_suffix}.png", dpi=300, bbox_inches="tight")


def run_statistical_tests(original_df: pd.DataFrame, synthetic_df: pd.DataFrame, label_cols: list):
    features_orig = original_df.drop(columns=label_cols)
    features_synth = synthetic_df.drop(columns=label_cols)
    combined_features = pd.concat([features_orig, features_synth], ignore_index=True)
    groups = ["Original"] * len(features_orig) + ["Synthetic"] * len(features_synth)

    if combined_features.shape[0] <= combined_features.shape[1]:
        print("Warning: n_samples <= n_features. Subsetting features for Royston test.")
        test_data = combined_features.iloc[:, :combined_features.shape[0]-1]
    else:
        test_data = combined_features
        
    royston_test = pingouin.multivariate_normality(test_data, alpha=0.05)
    print(f"  Royston Test p-value: {royston_test.pval:.2e}")
    if not royston_test.normal:
        print("Data is NOT multivariate normal. PERMANOVA is appropriate.")
    else:
        print("Data is multivariate normal.")

    try:
        condensed_dm = pdist(combined_features.fillna(0), metric="euclidean")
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


def run_classification_analysis(original_df: pd.DataFrame, synthetic_df: pd.DataFrame, label_cols: list, file_suffix: str):
    original_df["Group"] = 0  # real
    synthetic_df["Group"] = 1  # synthetic
    combined_df = pd.concat([original_df, synthetic_df], ignore_index=True)
    X = combined_df.drop(columns=label_cols + ["Group"])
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
        f"Classifier Performance: Real vs. Synthetic ({file_suffix})",
        fontsize=16, y=1.03,
    )

    for i, (name, model) in enumerate(models.items()):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, y_pred)
        print(f"\n  Model: {name}")
        print(f"  Accuracy: {acc:.3f} (Chance level is ~{1 - y_test.mean():.3f})")
        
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
    plt.savefig(f"classification_analysis_{file_suffix}.png", dpi=300, bbox_inches="tight")


def main():
    experiments = [
        {
            "name": "MW1",
            "input_file": "EEG_Dataset_MW1.csv",
            "output_orig": "Original_Aggregated_MW1.csv",
            "output_synth": "Synthetic_Aggregated_MW1.csv",
            "label_cols": ["Score", "HR", "HRV", "Stress", "Low", "Medium", "High"],
        },
        {
            "name": "MW2",
            "input_file": "EEG_Dataset_MW2.csv",
            "output_orig": "Original_Aggregated_MW2.csv",
            "output_synth": "Synthetic_Aggregated_MW2.csv",
            "label_cols": ["Difficulty", "HR", "HRV", "Stress", "Low", "Medium", "High"],
        },
    ]

    for exp in experiments:
        original_agg_df = load_and_aggregate_mw_data(
            exp["input_file"], dataset_type=exp["name"]
        )
        if original_agg_df.empty:
            print(f"Skipping {exp['name']}: Could not load data.")
            continue
        
        synthetic_agg_df = create_synthetic_dataset(
            original_agg_df, 
            n_samples=N_SYNTHETIC_SAMPLES, 
            label_cols=exp["label_cols"]
        )
        
        original_agg_df.to_csv(exp["output_orig"], index=False)
        synthetic_agg_df.to_csv(exp["output_synth"], index=False)
        print(f"Saved aggregated datasets for {exp['name']}.")
        
        plot_distribution_comparison(original_agg_df, synthetic_agg_df, exp["label_cols"], exp["name"])
        compare_correlation_matrices(original_agg_df, synthetic_agg_df, exp["label_cols"], exp["name"])
        perform_dimensionality_analysis(original_agg_df, synthetic_agg_df, exp["label_cols"], exp["name"])
        run_statistical_tests(original_agg_df, synthetic_agg_df, exp["label_cols"])
        run_classification_analysis(original_agg_df, synthetic_agg_df, exp["label_cols"], exp["name"])
    plt.show()


if __name__ == "__main__":
    main()