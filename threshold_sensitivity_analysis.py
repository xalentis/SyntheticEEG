import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import pdist, cdist, mahalanobis
from scipy.stats import sem

warnings.filterwarnings("ignore")

INPUT_FILE = "Original_Dataset_Stress.csv"
N_SYNTHETIC_SAMPLES = 70
SYNTHESIS_NOISE_LEVEL = 0.05
THRESHOLDS_TO_TEST = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
N_RUNS = 30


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
            cols = [c for c in data.columns if c.startswith(band) and region in c]
            if not cols:
                if region == "Frontal":
                    cols = [c for c in data.columns if c.startswith(band) and ("Fp" in c or "F" in c)]
                elif region == "Central":
                    cols = [c for c in data.columns if c.startswith(band) and "C" in c]
                elif region == "Parietal":
                    cols = [c for c in data.columns if c.startswith(band) and "P" in c]
                elif region == "Occipital":
                    cols = [c for c in data.columns if c.startswith(band) and "O" in c]

            if cols:
                agg_df[f"{band} {region}"] = data[cols].mean(axis=1)
    return agg_df


def generate_synthetic_sample(s1: np.ndarray, s2: np.ndarray, noise_level: float) -> np.ndarray:
    interpolation_factor = np.random.uniform(0.3, 0.7)
    new_sample = s1 + (s2 - s1) * interpolation_factor

    noise = (
        np.random.normal(0, 1, new_sample.shape)
        * np.std(np.vstack((s1, s2)), axis=0)
        * noise_level
    )
    return new_sample + noise


def create_synthetic_dataset_with_threshold(original_df: pd.DataFrame, 
                                            n_samples: int, 
                                            threshold: float) -> pd.DataFrame:

    features_df = original_df.drop(columns="Stress")
    scaler = StandardScaler().fit(features_df)
    features_norm = scaler.transform(features_df)
    
    corr_matrix = np.corrcoef(features_norm)
    np.fill_diagonal(corr_matrix, 0)
    highly_corr_pairs = np.argwhere(corr_matrix > threshold)
    
    if len(highly_corr_pairs) == 0:
        return None

    synthetic_samples = []
    synthetic_labels = []
    
    for _ in range(n_samples):
        idx1, idx2 = highly_corr_pairs[np.random.randint(len(highly_corr_pairs))]
        sample1 = features_norm[idx1]
        sample2 = features_norm[idx2]
        
        new_norm_sample = generate_synthetic_sample(sample1, sample2, SYNTHESIS_NOISE_LEVEL)
        synthetic_samples.append(new_norm_sample)
        
        label1 = original_df.iloc[idx1]["Stress"]
        label2 = original_df.iloc[idx2]["Stress"]
        synthetic_labels.append(label1 if np.random.rand() > 0.5 else label2)

    synthetic_features = scaler.inverse_transform(np.array(synthetic_samples))
    synthetic_df = pd.DataFrame(synthetic_features, columns=features_df.columns)
    synthetic_df["Stress"] = synthetic_labels
    return synthetic_df


def calculate_mahalanobis_distance(df_real: pd.DataFrame, df_synth: pd.DataFrame) -> float:
    real_feat = df_real.drop(columns="Stress").values
    synth_feat = df_synth.drop(columns="Stress").values

    mu_real = np.mean(real_feat, axis=0)
    mu_synth = np.mean(synth_feat, axis=0)
    cov_real = np.cov(real_feat, rowvar=False)

    if cov_real.shape[0] > real_feat.shape[0]:
        cov_real += np.eye(cov_real.shape[0]) * 1e-6
        
    try:
        inv_cov = np.linalg.inv(cov_real)
        dist = mahalanobis(mu_real, mu_synth, inv_cov)
        return dist
    except np.linalg.LinAlgError:
        return np.nan

def calculate_energy_distance(df_real: pd.DataFrame, df_synth: pd.DataFrame) -> float:
    X = df_real.drop(columns="Stress").values
    Y = df_synth.drop(columns="Stress").values
    d_xy = cdist(X, Y, 'euclidean').mean()
    d_xx = pdist(X, 'euclidean').mean()
    d_yy = pdist(Y, 'euclidean').mean()
    
    return 2 * d_xy - d_xx - d_yy


def main():
    original_df = load_and_aggregate_data(INPUT_FILE)
    if original_df.empty:
        return

    results = []

    for thresh in THRESHOLDS_TO_TEST:
        mahal_scores = []
        energy_scores = []
        success_count = 0
        
        for i in range(N_RUNS):
            synth_df = create_synthetic_dataset_with_threshold(
                original_df, N_SYNTHETIC_SAMPLES, thresh
            )
            
            if synth_df is None:
                continue
            
            m_dist = calculate_mahalanobis_distance(original_df, synth_df)
            e_dist = calculate_energy_distance(original_df, synth_df)
            
            if not np.isnan(m_dist):
                mahal_scores.append(m_dist)
                energy_scores.append(e_dist)
                success_count += 1

        if success_count > 0:
            m_mean = np.mean(mahal_scores)
            m_ci = 1.96 * sem(mahal_scores)
            
            e_mean = np.mean(energy_scores)
            e_ci = 1.96 * sem(energy_scores)
            
            results.append({
                "Threshold": thresh,
                "Mahalanobis_Mean": m_mean,
                "Mahalanobis_CI": m_ci,
                "Energy_Mean": e_mean,
                "Energy_CI": e_ci,
                "Successful_Runs": success_count
            })
        else:
            results.append({
                "Threshold": thresh,
                "Mahalanobis_Mean": np.nan, "Mahalanobis_CI": np.nan,
                "Energy_Mean": np.nan, "Energy_CI": np.nan,
                "Successful_Runs": 0
            })

    results_df = pd.DataFrame(results)
    
    print("\nSENSITIVITY ANALYSIS RESULTS: Threshold vs. Distribution Fidelity")
    print(f"{'Threshold':<10} | {'Mahalanobis Dist (Mean ± 95% CI)':<35} | {'Energy Dist (Mean ± 95% CI)':<35}")
    
    for _, row in results_df.iterrows():
        if row['Successful_Runs'] > 0:
            m_str = f"{row['Mahalanobis_Mean']:.3f} ± {row['Mahalanobis_CI']:.3f}"
            e_str = f"{row['Energy_Mean']:.3f} ± {row['Energy_CI']:.3f}"
            print(f"{row['Threshold']:<10.1f} | {m_str:<35} | {e_str:<35}")
        else:
            print(f"{row['Threshold']:<10.1f} | {'N/A (No Correlated Pairs)':<35} | {'N/A':<35}")
    print("Note: Lower distance values indicate higher fidelity (synthetic distribution is closer to original).")
    print("Mahalanobis: Parametric distance between centroids.")
    print("Energy Distance: Non-parametric distance capturing full multivariate geometry.")

if __name__ == "__main__":
    main()