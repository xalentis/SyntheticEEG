import numpy as np
import pandas as pd
import mne
import warnings
import xgboost as xgb
from scipy.io import loadmat
from sklearn.model_selection import train_test_split, RandomizedSearchCV, KFold
from sklearn.preprocessing import MinMaxScaler
from mne.preprocessing import ICA
from mne_icalabel import label_components
import scipy.signal as signal
from pathlib import Path
from typing import List, Dict, Tuple

warnings.simplefilter(action='ignore', category=FutureWarning)
mne.set_log_level(verbose="WARNING")
np.random.seed(42)


INPUT_DIR = Path("FAS")
OUTPUT_MODEL = Path("fatigue_model.json")
CHANNELS_LIST: List[str] = ["Fp1", "C3", "P7", "O1", "Fp2", "C4", "P8", "O2"]
CH_TYPES: List[str] = ["eeg"] * len(CHANNELS_LIST)
RAW_SFREQ: int = 250
REGION_PICKS: Dict[str, List[str]] = {
    "Frontal": ["Fp1", "Fp2"],
    "Central": ["C3", "C4"],
    "Parietal": ["P7", "P8"],
    "Occipital": ["O1", "O2"],
}

# 8 channels * 5 bands = 40 features
N_EEG_FEATURES = sum(len(channels) for channels in REGION_PICKS.values()) * 5

FREQ_BANDS: Dict[str, Tuple[float, float]] = {
    "Delta": (1.0, 4.0),
    "Theta": (4.0, 8.0),
    "Alpha": (8.0, 13.0),
    "Beta": (13.0, 30.0),
    "Gamma": (30.0, 45.0),
}

FILTER_LOW: float = 1.0
FILTER_HIGH: float = 45.0
ICA_COMPONENTS: int = 6
RESAMPLE_FREQ: int = 250
EPOCH_DURATION_S: int = 10

scaler = MinMaxScaler()
scaler2 = MinMaxScaler(feature_range=(1, 3))


def calculate_rolling_rmssd_from_bvp(bvp_signal, sampling_rate, window_size_seconds=10, step_size_seconds=10):
    peaks, _ = signal.find_peaks(bvp_signal, distance=sampling_rate * 0.5)
    rr_intervals = np.diff(peaks) / sampling_rate * 1000
    rr_time_stamps = peaks[1:] / sampling_rate
    rmssd_values = []
    time_stamps = []
    window_size_samples = window_size_seconds
    step_size_samples = step_size_seconds

    for start_idx in range(0, len(rr_intervals) - window_size_samples + 1, step_size_samples):
        end_idx = start_idx + window_size_samples
        window_rr_intervals = rr_intervals[start_idx:end_idx]

        if len(window_rr_intervals) > 1:
            rr_diff = np.diff(window_rr_intervals)
            rmssd = np.sqrt(np.mean(rr_diff ** 2))
        else:
            rmssd = np.nan
        rmssd_values.append(rmssd)
        time_stamps.append(rr_time_stamps[start_idx + len(window_rr_intervals) // 2])

    return rmssd_values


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


def main():
    dataset = pd.DataFrame()
    
    scores_list = [32, 29, 35, 41, 26, 40, 21, 26, 19, 19, 16]
    scores_array = np.array(scores_list).reshape(-1, 1)
    scores_scaled = scaler2.fit_transform(scores_array)
    scores_scaled = scores_scaled.flatten().tolist()
    scores = [round(num) for num in scores_scaled]
    subjects = ["S01", "S02", "S05", "S06", "S011", "S012", "S013", "S014", "S015", "S016", "S017"]

    for idx, subject in enumerate(subjects):
        print(f"Processing Subject: {subject}")
        
        try:
            e4_mat_path = INPUT_DIR / "E4" / f"{subject}R01.mat"
            eeg_mat_path = INPUT_DIR / "EEG" / f"{subject}R01F.mat"
            
            temp_e4 = loadmat(e4_mat_path, simplify_cells=True)
            HR = temp_e4['HR']
            bvp = temp_e4['BVP']
            hrv = calculate_rolling_rmssd_from_bvp(bvp, 64)
            
            HRV = []
            for hrv_entry in hrv:
                HRV.extend([hrv_entry] * 10)
            HRV = HRV[0:len(HR)]
            
            temp_eeg = loadmat(eeg_mat_path, simplify_cells=True)
            df = pd.DataFrame(temp_eeg["Samples"], columns=CHANNELS_LIST)
            
            info = mne.create_info(ch_names=CHANNELS_LIST, sfreq=RAW_SFREQ, ch_types=CH_TYPES)
            samples = df.T / 1e8
            data_raw = mne.io.RawArray(samples, info)
            
            montage = mne.channels.make_standard_montage('standard_1020')
            data_raw.set_montage(montage)
            data_raw.set_eeg_reference(ref_channels="average")
            
            data_filtered = data_raw.copy().filter(l_freq=FILTER_LOW, h_freq=100.0)
            
            ica = ICA(n_components=ICA_COMPONENTS, method='infomax', random_state=42, fit_params=dict(extended=True))
            ica.fit(data_filtered)
            ic_labels = label_components(data_filtered, ica, method="iclabel")
            labels = ic_labels["labels"]
            exclude_idx = [i for i, label in enumerate(labels) if label not in ["brain", "other"]]
            
            reconstructed = data_filtered.copy()
            ica.apply(reconstructed, exclude=exclude_idx)
            
            data_filtered = reconstructed.filter(l_freq=FILTER_LOW, h_freq=FILTER_HIGH)
            
            epochs = mne.make_fixed_length_epochs(data_filtered, duration=EPOCH_DURATION_S, preload=True)
            
            if len(epochs) == 0:
                continue

            for i in range(len(epochs)):
                single_epoch_obj = epochs[i]
                psd_features = calculate_psd_for_epoch(single_epoch_obj, REGION_PICKS, FREQ_BANDS)
                psd_features["HR"] = np.mean(HR[idx:(idx + 10)])
                psd_features["HRV"] = np.mean(HRV[idx:(idx + 10)])
                psd_features["Fatigue"] = scores[idx]
                
                dataset = pd.concat([dataset, psd_features], axis=0, ignore_index=True)

        except FileNotFoundError as e:
            print(f"Data file not found for {subject}: {e}")
        except Exception as e:
            print(f"Failed to process {subject}: {e}")

    if dataset.empty:
        return

    dataset = normalize_features(dataset)
    dataset = dataset.fillna(0)
    X = dataset.iloc[:, :(N_EEG_FEATURES + 2)]
    y = dataset["Fatigue"].values
    np.random.seed(42)
    
    model_gs = xgb.XGBRegressor(random_state=42)
    param_grid = dict(
        max_depth=[2, 4, 6, 8],
        n_estimators=[100, 200, 300, 400, 500, 700, 900],
        eta=[0.1, 0.3, 0.5, 0.7],
        subsample=[0.3, 0.5, 0.7, 0.9],
        colsample_bytree=[0.3, 0.5, 0.8, 0.9]
    )

    kfold = KFold(n_splits=4, shuffle=True, random_state=42)

    random_search = RandomizedSearchCV(
        model_gs, 
        param_distributions=param_grid, 
        n_iter=100,
        n_jobs=-1,
        cv=kfold, 
        verbose=1,
        random_state=42
    )
    
    grid_result = random_search.fit(X, y)
    best_params = grid_result.best_params_
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)
    model = xgb.XGBRegressor(
        **best_params, 
        random_state=42,
        eval_metric="rmse",
        early_stopping_rounds=10
    )
    
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        verbose=False
    )
    
    scores = model.evals_result()
    rmse = scores["validation_1"]["rmse"][-1]
    print(f"Final Test RMSE: {rmse:.5f}") # RMSE: 0.18543
    model.save_model(OUTPUT_MODEL)


if __name__ == "__main__":
    main()