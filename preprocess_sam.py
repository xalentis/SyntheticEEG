import numpy as np
import pandas as pd
import warnings
import mne
import xgboost as xgb
from scipy.io import loadmat
from mne.preprocessing import ICA
from mne_icalabel import label_components
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path
from typing import List, Dict, Tuple

warnings.simplefilter(action="ignore", category=FutureWarning)
mne.set_log_level(verbose="WARNING")
np.random.seed(42)

INPUT_DIR = Path("SAM")
OUTPUT_CSV = Path("EEG_Dataset_SAM.csv")
CHANNELS_LIST: List[str] = [
    "Cz", "Fz", "Fp1", "F7", "F3", "FC1", "C3", "FC5", "FT9", "T7", "CP5", "CP1", "P3", 
    "P7", "PO9", "O1", "Pz", "Oz", "O2", "PO10", "P8", "P4", "CP2", "CP6", "T8", "FT10", 
    "FC6", "C4", "FC2", "F4", "F8", "Fp2",
]
CH_TYPES: List[str] = ["eeg"] * len(CHANNELS_LIST)
RAW_SFREQ: int = 128
REGION_PICKS: Dict[str, List[str]] = {
    "Frontal": ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"],
    "Central": ["C3", "C4", "Cz"],
    "Parietal": ["P3", "P4", "P7", "P8", "Pz"],
    "Occipital": ["O1", "O2"],
    "Temporal": ["T7", "T8"],
}

# 19 channels * 5 bands = 95 features
N_EEG_FEATURES = sum(len(channels) for channels in REGION_PICKS.values()) * 5

FREQ_BANDS: Dict[str, Tuple[float, float]] = {
    "Alpha": (8.0, 13.0),
    "Beta": (13.0, 30.0),
    "Delta": (1.0, 4.0),
    "Theta": (4.0, 8.0),
    "Gamma": (30.0, 45.0),
}

FILTER_LOW: float = 1.0
FILTER_HIGH: float = 45.0
ICA_COMPONENTS: int = 15
RESAMPLE_FREQ: int = 250
EPOCH_DURATION_S: int = 10

scaler = MinMaxScaler()
model_stress = xgb.XGBRegressor()
model_stress.load_model("stress_model.json")

stress_features = ["AlphaFp1", "AlphaFp2", "AlphaF3", "AlphaF4", "AlphaF7", "AlphaF8",
       "AlphaFz", "AlphaC3", "AlphaC4", "AlphaCz", "AlphaP3", "AlphaP4",
       "AlphaPz", "AlphaO1", "AlphaO2", "BetaFp1", "BetaFp2", "BetaF3",
       "BetaF4", "BetaF7", "BetaF8", "BetaFz", "BetaC3", "BetaC4", "BetaCz",
       "BetaP3", "BetaP4", "BetaPz", "BetaO1", "BetaO2", "DeltaFp1",
       "DeltaFp2", "DeltaF3", "DeltaF4", "DeltaF7", "DeltaF8", "DeltaFz",
       "DeltaC3", "DeltaC4", "DeltaCz", "DeltaP3", "DeltaP4", "DeltaPz",
       "DeltaO1", "DeltaO2", "ThetaFp1", "ThetaFp2", "ThetaF3", "ThetaF4",
       "ThetaF7", "ThetaF8", "ThetaFz", "ThetaC3", "ThetaC4", "ThetaCz",
       "ThetaP3", "ThetaP4", "ThetaPz", "ThetaO1", "ThetaO2", "GammaFp1",
       "GammaFp2", "GammaF3", "GammaF4", "GammaF7", "GammaF8", "GammaFz",
       "GammaC3", "GammaC4", "GammaCz", "GammaP3", "GammaP4", "GammaPz",
       "GammaO1", "GammaO2"]

model_fatigue = xgb.XGBRegressor()
model_fatigue.load_model("fatigue_model.json")

fatigue_features = ["AlphaFp1", "AlphaFp2", "AlphaC3", "AlphaC4", "AlphaP7", "AlphaP8",
       "AlphaO1", "AlphaO2", "BetaFp1", "BetaFp2", "BetaC3", "BetaC4",
       "BetaP7", "BetaP8", "BetaO1", "BetaO2", "DeltaFp1", "DeltaFp2",
       "DeltaC3", "DeltaC4", "DeltaP7", "DeltaP8", "DeltaO1", "DeltaO2",
       "ThetaFp1", "ThetaFp2", "ThetaC3", "ThetaC4", "ThetaP7", "ThetaP8",
       "ThetaO1", "ThetaO2", "GammaFp1", "GammaFp2", "GammaC3", "GammaC4",
       "GammaP7", "GammaP8", "GammaO1", "GammaO2", "HR", "HRV"]

model_effort = xgb.XGBRegressor()
model_effort.load_model("effort_model.json")

model_frustration = xgb.XGBRegressor()
model_frustration.load_model("frustration_model.json")

model_mental_demand = xgb.XGBRegressor()
model_mental_demand.load_model("mental_demand_model.json")

model_physical_demand = xgb.XGBRegressor()
model_physical_demand.load_model("physical_demand_model.json")

model_temporal_demand = xgb.XGBRegressor()
model_temporal_demand.load_model("temporal_demand_model.json")

demand_features = ["AlphaFp1", "AlphaFp2", "AlphaP3", "AlphaP4", "AlphaT7", "AlphaT8",
       "BetaFp1", "BetaFp2", "BetaP3", "BetaP4", "BetaT7", "BetaT8",
       "DeltaFp1", "DeltaFp2", "DeltaP3", "DeltaP4", "DeltaT7", "DeltaT8",
       "ThetaFp1", "ThetaFp2", "ThetaP3", "ThetaP4", "ThetaT7", "ThetaT8",
       "GammaFp1", "GammaFp2", "GammaP3", "GammaP4", "GammaT7", "GammaT8", "HR", "HRV"]


def normalize_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    column_names_to_normalize = dataframe.columns[:N_EEG_FEATURES]
    x = dataframe[column_names_to_normalize].values
    x_scaled = scaler.fit_transform(x)
    df_temp = pd.DataFrame(x_scaled, columns=column_names_to_normalize, index=dataframe.index)
    dataframe[column_names_to_normalize] = df_temp
    return dataframe


def calculate_psd_for_epoch(epoch: mne.Epochs,region_picks: Dict[str, List[str]],freq_bands: Dict[str, Tuple[float, float]]) -> pd.DataFrame:
    all_bands_data = []

    spectrum = epoch.compute_psd(
        method="welch",
        fmin=FILTER_LOW,
        fmax=FILTER_HIGH,
        picks="eeg",
    )
    psds, freqs = spectrum.get_data(return_freqs=True)
    channel_names = spectrum.ch_names

    for band_name, (fmin, fmax) in freq_bands.items():
        freq_mask = (freqs >= fmin) & (freqs < fmax)
        
        for region_name, region_channels in region_picks.items():
            picks_for_region = [ch for ch in region_channels if ch in channel_names]
            channel_mask = [ch_name in picks_for_region for ch_name in channel_names]
            
            if not picks_for_region:
                continue

            psds_band_region = psds[:, channel_mask, :][:, :, freq_mask].mean(axis=-1)
            columns = [f"{band_name}{ch_name}" for ch_name in channel_names if ch_name in picks_for_region]
            
            band_df = pd.DataFrame(psds_band_region * 1e12, columns=columns)
            all_bands_data.append(band_df)
            
    return pd.concat(all_bands_data, axis=1)


def process_mat_file(filepath: Path) -> mne.Epochs:
    temp = loadmat(filepath, simplify_cells=True)
    df = pd.DataFrame(temp["Data"].T, columns=CHANNELS_LIST)
    
    info = mne.create_info(ch_names=CHANNELS_LIST, sfreq=RAW_SFREQ, ch_types=CH_TYPES)
    samples = df.T / 1e8
    data_raw = mne.io.RawArray(samples, info)
    montage = mne.channels.make_standard_montage('standard_1020')
    data_raw.set_montage(montage)
    data_raw.set_eeg_reference(ref_channels="average")
    data_filtered = data_raw.copy().filter(l_freq=FILTER_LOW, h_freq=45.0)
    
    ica = ICA(
        n_components=ICA_COMPONENTS,
        method="infomax",
        random_state=42,
        fit_params=dict(extended=True)
    )
    ica.fit(data_filtered)
    ic_labels = label_components(data_filtered, ica, method="iclabel")
    labels = ic_labels["labels"]
    exclude_idx = [idx for idx, label in enumerate(labels) if label not in ["brain", "other"]]
    
    reconstructed = data_filtered.copy()
    ica.apply(reconstructed, exclude=exclude_idx)
    data_filtered = reconstructed.filter(l_freq=FILTER_LOW, h_freq=FILTER_HIGH)
    data_filtered = data_filtered.resample(sfreq=RESAMPLE_FREQ)
    epochs = mne.make_fixed_length_epochs(data_filtered, duration=EPOCH_DURATION_S, preload=True)
    return epochs


def main():
    final_dataset = pd.DataFrame()
    tasks = ["Relax", "Mirror_image", "Arithmetic", "Stroop"]
    
    for subject in range(1, 41):
        print(f"Processing Subject: {subject}")
        for task in tasks:
            for trial in range(1, 4):
                filepath = INPUT_DIR / f"{task}_sub_{subject}_trial{trial}.mat"
                
                if not filepath.exists():
                    print(f"  File not found, skipping: {filepath.name}")
                    continue
                
                try:
                    epochs = process_mat_file(filepath)
                    
                    if len(epochs) == 0:
                        print(f"  Skipping {filepath.name}: No epochs created.")
                        continue
                        
                    for i in range(len(epochs)):
                        single_epoch_obj = epochs[i]
                        psd_features = calculate_psd_for_epoch(single_epoch_obj, REGION_PICKS, FREQ_BANDS)

                        try:
                            psd_features_for_model = psd_features[stress_features]
                        except KeyError as e:
                            print(f"  Error: Missing feature {e}. Skipping epoch.")
                            continue
                        psd_features["Stress"] = model_stress.predict(psd_features_for_model)[0]
                        psd_features["Subject"] = str(subject)
                        psd_features["Index"] = str(i)
                        psd_features["Task"] = task.replace("_", " ")
                        psd_features["Trial"] = str(trial)
                        final_dataset = pd.concat([final_dataset, psd_features], axis=0, ignore_index=True)
                
                except Exception as e:
                    print(f"  Error processing {filepath.name}: {e}")
                    continue

    if not final_dataset.empty:
        eeg_cols = [col for col in final_dataset.columns if col in psd_features.columns and col not in ["Stress", "Subject", "Index", "Task", "Trial"]]
        meta_cols = [col for col in final_dataset.columns if col not in eeg_cols]
        final_dataset = final_dataset[eeg_cols + meta_cols]
        final_dataset = normalize_features(final_dataset)
        final_dataset.to_csv(OUTPUT_CSV, index=False)


if __name__ == "__main__":
    main()