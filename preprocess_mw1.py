import numpy as np
import pandas as pd
import warnings
import mne
from mne.preprocessing import ICA
from mne_icalabel import label_components
from sklearn.preprocessing import MinMaxScaler
import xgboost
from pathlib import Path
from typing import List, Dict, Tuple

warnings.simplefilter(action="ignore", category=FutureWarning)
mne.set_log_level(verbose="WARNING")
np.random.seed(42)

INPUT_DIR = Path("MentalWorkloadEEG")
OUTPUT_CSV = Path("EEG_Dataset_MW1.csv")
STRESS_MODEL_FILE = Path("stress_simple_model.json")

CHANNELS_TO_PICK: List[str] = [
    "AF3", "AF4", "F3", "F4", "F7", "F8", "FC5",
    "FC6", "P7", "P8", "T7", "T8", "O1", "O2",
]
CH_TYPES: List[str] = ["eeg"] * len(CHANNELS_TO_PICK)
RAW_SFREQ: int = 128

REGION_PICKS: Dict[str, List[str]] = {
    "Frontal": ["AF3", "AF4", "F3", "F4", "F7", "F8"],
    "Central": ["FC5", "FC6"],
    "Parietal": ["P7", "P8"],
    "Occipital": ["O1", "O2"],
    "Temporal": ["T7", "T8"],
}

FREQ_BANDS: Dict[str, Tuple[float, float]] = {
    "Delta": (1.0, 4.0),
    "Theta": (4.0, 8.0),
    "Alpha": (8.0, 13.0),
    "Beta": (13.0, 30.0),
    "Gamma": (30.0, 45.0),
}

FILTER_LOW: float = 1.0
FILTER_HIGH: float = 45.0
ICA_COMPONENTS: int = 10
RESAMPLE_FREQ: int = 250
EPOCH_DURATION_S: int = 10

N_EEG_FEATURES = len(CHANNELS_TO_PICK) * len(FREQ_BANDS) # 14 * 5 = 70
STRESS_FEATURES = ["HR", "HRV"]
scaler = MinMaxScaler()


def upsample(lst, target_length):
    o_indices = np.linspace(0, len(lst) - 1, num=len(lst))
    t_indices = np.linspace(0, len(lst) - 1, num=target_length)
    upsampled = np.interp(t_indices, o_indices, lst)
    return upsampled.tolist()


def downsample(lst, target_length):
    step = len(lst) / target_length
    downsampled = []
    for i in range(target_length):
        start = int(i * step)
        end = int((i + 1) * step)
        chunk = lst[start:end]
        chunk_mean = sum(chunk) / len(chunk) if chunk else 0
        downsampled.append(chunk_mean)
    return downsampled


def calculate_rolling_rmssd(ibi_list, sampling_rate=0.5, window_size=10, step_size=10):
    ibi_seconds = np.array(ibi_list) / 1000
    window_samples = int(window_size * sampling_rate)
    step_samples = int(step_size * sampling_rate)
    rolling_rmssd = []
    for start in range(0, len(ibi_seconds) - window_samples + 1, step_samples):
        window = ibi_seconds[start:start + window_samples]
        successive_diffs = np.diff(window)
        rmssd = np.sqrt(np.mean(successive_diffs ** 2))
        rolling_rmssd.append(rmssd)
    return rolling_rmssd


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
            channel_mask = [ch_name in region_channels for ch_name in channel_names]
            psds_band_region = psds[:, channel_mask, :][:, :, freq_mask].mean(axis=-1)
            columns = [f"{band_name}{ch_name}" for ch_name in channel_names if ch_name in region_channels]
            band_df = pd.DataFrame(psds_band_region * 1e12, columns=columns)
            all_bands_data.append(band_df)
    return pd.concat(all_bands_data, axis=1)


def main():
    final_dataset = pd.DataFrame()
    model_stress = xgboost.XGBClassifier()
    model_stress.load_model(STRESS_MODEL_FILE)
    subjects = ["01", "02", "03", "04", "05", "06", "07", "08", "10", "11", "12", "13", "15"]
    
    try:
        scores_data = pd.read_parquet(INPUT_DIR / "data_n_back_test" / "game_performance" / "game_scores.parquet", engine="pyarrow")
        hr_data = pd.read_parquet(INPUT_DIR / "data_n_back_test" / "ecg" / "ecg_hr.parquet", engine="pyarrow")
        ibi_data = pd.read_parquet(INPUT_DIR / "data_n_back_test" / "ecg" / "ecg_ibi.parquet", engine="pyarrow")
        eeg_data = pd.read_parquet(INPUT_DIR / "data_n_back_test" / "eeg" / "eeg.parquet", engine="pyarrow")
    except FileNotFoundError as e:
        print(f"Error loading data: {e}. Please check file paths.")
        return

    for subject in subjects:
        print(f"Processing Subject: {subject}")
        for test in range(1, 4):
            try:
                score_mean = np.mean(scores_data.loc[(scores_data["subject"] == f"subject_{subject}") & (scores_data["test"] == str(test))]["score"].values[0])
                hr = hr_data.loc[(hr_data["subject"] == f"subject_{subject}") & (hr_data["test"] == test)]["hr"].values
                ibi = ibi_data.loc[(ibi_data["subject"] == f"subject_{subject}") & (ibi_data["test"] == test)]["rr_int"].values.tolist()
                hrv = calculate_rolling_rmssd(ibi)
                
                eeg_subset = eeg_data.loc[(eeg_data["subject"] == f"subject_{subject}") & (eeg_data["test"] == test)]
                eeg_subset = eeg_subset[[f"EEG.{ch}" for ch in CHANNELS_TO_PICK]]
                eeg_subset = pd.DataFrame.transpose(eeg_subset)

                if eeg_subset.empty:
                    print(f"  Skipping Test {test} for Subject {subject}: No EEG data.")
                    continue

                info = mne.create_info(ch_names=CHANNELS_TO_PICK, ch_types=CH_TYPES, sfreq=RAW_SFREQ)
                data_raw = mne.io.RawArray(eeg_subset, info)
                montage = mne.channels.make_standard_montage("standard_1020")
                data_raw.set_montage(montage)
                data_raw.set_eeg_reference(ref_channels="average")
                data_filtered = data_raw.filter(l_freq=FILTER_LOW, h_freq=45.0)

                ica = ICA(
                    n_components=ICA_COMPONENTS,
                    method="infomax",
                    random_state=42,
                    fit_params=dict(extended=True),
                )
                ica.fit(data_filtered)
                ic_labels = label_components(data_filtered, ica, method="iclabel")
                labels = ic_labels["labels"]
                exclude_idx = [idx for idx, label in enumerate(labels) if label not in ["brain", "other"]]
                
                reconstructed = data_filtered.copy()
                ica.apply(reconstructed, exclude=exclude_idx)
                data_filtered = reconstructed.copy().filter(l_freq=FILTER_LOW, h_freq=FILTER_HIGH)
                data_filtered = data_filtered.copy().resample(sfreq=RESAMPLE_FREQ)
                epochs = mne.make_fixed_length_epochs(data_filtered, duration=EPOCH_DURATION_S, preload=True)
                
                if len(epochs) == 0:
                    print(f"  Skipping Test {test} for Subject {subject}: No epochs created.")
                    continue

                HR = upsample(hr, len(epochs))
                HRV = downsample(hrv, len(epochs))
                
                for i in range(len(epochs)):
                    single_epoch_obj = epochs[i]
                    psd_features = calculate_psd_for_epoch(single_epoch_obj, REGION_PICKS, FREQ_BANDS)
                    psd_features["HR"] = HR[i]
                    psd_features["HRV"] = HRV[i]
                    psd_features["Subject"] = str(subject)
                    psd_features["Test"] = str(test)
                    psd_features["Score"] = str(score_mean)
                    psd_features["Stress"] = model_stress.predict_proba(psd_features[STRESS_FEATURES])[0][1]
                    psd_features["Index"] = str(i)
                    final_dataset = pd.concat([final_dataset, psd_features], axis=0, ignore_index=True)
            
            except Exception as e:
                print(f"  Error processing Subject {subject}, Test {test}: {e}")
                continue

    if not final_dataset.empty:
        final_dataset = normalize_features(final_dataset)
        final_dataset.to_csv(OUTPUT_CSV, index=False)


if __name__ == "__main__":
    main()