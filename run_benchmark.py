import pandas as pd
import numpy as np
from sdv.single_table import TVAESynthesizer
from sdv.metadata import SingleTableMetadata
from scipy.spatial.distance import mahalanobis
import warnings

from generate_stress import (
    load_and_aggregate_data, 
    create_synthetic_dataset,
    INPUT_FILE,
    N_SYNTHETIC_SAMPLES
)

warnings.filterwarnings("ignore")


def generate_null_model(original_df: pd.DataFrame, n_samples: int) -> pd.DataFrame:
    features = original_df.drop(columns="Stress")
    labels = original_df["Stress"]
    mu = features.mean()
    cov = features.cov()
    synth_features = np.random.multivariate_normal(mu, cov, n_samples)
    synth_df = pd.DataFrame(synth_features, columns=features.columns)
    class_probs = labels.value_counts(normalize=True)
    synth_df["Stress"] = np.random.choice(
        class_probs.index, 
        size=n_samples, 
        p=class_probs.values
    )
    
    return synth_df


def generate_deep_model(original_df: pd.DataFrame, n_samples: int) -> pd.DataFrame:

    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(original_df)
    synthesizer = TVAESynthesizer(metadata, epochs=100) 
    synthesizer.fit(original_df)
    synth_df = synthesizer.sample(num_rows=n_samples)
    return synth_df


def calculate_mahalanobis_distance(df_real: pd.DataFrame, df_synth: pd.DataFrame) -> float:
    real_feat = df_real.drop(columns="Stress").values
    synth_feat = df_synth.drop(columns="Stress").values
    
    mu_real = np.mean(real_feat, axis=0)
    mu_synth = np.mean(synth_feat, axis=0)
    cov_real = np.cov(real_feat, rowvar=False)
    cov_real += np.eye(cov_real.shape[0]) * 1e-6
    
    try:
        inv_cov = np.linalg.inv(cov_real)
        dist = mahalanobis(mu_real, mu_synth, inv_cov)
        return dist
    except np.linalg.LinAlgError:
        return np.nan


def run_benchmark():
    original_df = load_and_aggregate_data(INPUT_FILE)
    if original_df.empty: return

    n_runs = 5
    results = []
    
    for i in range(n_runs):
        print(f"Run {i+1}/{n_runs}")
        df_yours = create_synthetic_dataset(original_df, N_SYNTHETIC_SAMPLES)
        dist_yours = calculate_mahalanobis_distance(original_df, df_yours)

        df_null = generate_null_model(original_df, N_SYNTHETIC_SAMPLES)
        dist_null = calculate_mahalanobis_distance(original_df, df_null)
        
        df_deep = generate_deep_model(original_df, N_SYNTHETIC_SAMPLES)
        dist_deep = calculate_mahalanobis_distance(original_df, df_deep)
        
        results.append({
            "Run": i,
            "Proposed Method": dist_yours,
            "Null Model (MVN)": dist_null,
            "Deep Model (TVAE)": dist_deep
        })

    res_df = pd.DataFrame(results).drop(columns="Run")
    summary = pd.DataFrame({
        "Mean Mahalanobis Dist": res_df.mean(),
        "Std Dev": res_df.std(),
        "95% CI": 1.96 * res_df.sem()
    })
    
    print("BENCHMARK RESULTS: PROPOSED METHOD vs. ALTERNATIVES")
    print("Metric: Mahalanobis Distance (Lower is Better)")
    print(summary)


if __name__ == "__main__":
    run_benchmark()