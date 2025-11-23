# A Statistical Approach for Synthetic EEG Data Generation

Gideon Vos, Maryam Ebrahimpour, Liza van Eijk, Zoltan Sarnyai, Mostafa Rahimi Azghadi


Large, high-quality EEG datasets remain difficult to obtain due to the cost, time burden, and privacy constraints associated with EEG acquisition. To address these challenges, we propose a transparent, statistically grounded method for generating synthetic EEG data that preserves the distributional, correlational, and structural properties of real recordings. Using three EEG datasets spanning stress, cognitive tasks, and mental workload, we derived region-wise power spectral density features and generated synthetic samples via correlation-guided interpolation with controlled noise injection. A multi-stage validation framework, including kernel density estimation, correlation structure comparison, participation ratio analysis, machine-learning–based distinguishability tests, and PERMANOVA demonstrated high fidelity between synthetic and original data. Synthetic datasets were statistically indistinguishable from real recordings for three of four experiments, and classification models performed at chance when discriminating real from synthetic samples. The proposed method retained inter-feature relationships and intrinsic data complexity while avoiding the computational cost and mode-collapse tendencies of deep generative models. This work provides an interpretable and scalable approach for privacy-preserving EEG data augmentation, supporting broader access to high-quality EEG resources for machine learning and neuroscience research.

Parameters:

Data Splitting: We utilized a stratified 70/30 train-test split (test_size=0.3, random_state=42) to ensure class balance was preserved in the held-out test set.

Preprocessing: Features were standardized using Z-score normalization (StandardScaler) fitted only on the training data to prevent data leakage.

Hyperparameters:

Random Forest: 100 estimators (n_estimators=100), maximum depth of 8 (max_depth=8), and a minimum sample split of 5 (min_samples_split=5).

LDA: Solved using Least Squares (solver='lsqr') with automatic shrinkage (shrinkage='auto') to handle potential multicollinearity in the feature space.

Metrics: As seen in the code, our analysis pipeline calculates Accuracy, Confusion Matrices, ROC-AUC, and Precision-Recall curves to comprehensively assess performance beyond simple accuracy.

# Installation & Usage

## Prerequisites

Ensure you have **Python 3.8+** installed. It is recommended to use a virtual environment to manage dependencies.

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
.\venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

## Install Dependencies

Install the required libraries (including pyarrow for reading Parquet files):

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost scipy mne mne-icalabel torch pingouin scikit-bio pyarrow
```

## Data Directory Structure

The scripts depend on the following directory layout at your project root:

```
/Project_Root
│
├── /E4                   # Required for make_simple_stress_model.py
├── /EEGStress            # Required for make_stress_model.py
├── /FAS                  # Required for make_fatigue_model.py
├── /MentalWorkloadEEG    # Required for preprocess_mw1.py & preprocess_mw2.py
├── /WAUC                 # Required for make_workload_model.py
│
└── [Python Scripts]
```

Ensure these folders contain the corresponding raw EEG/physiological datasets.

## Execution Sequence

Run the scripts in the order below to ensure all models and processed datasets are produced correctly.

### Phase 1: Train Base Classifiers

These scripts process raw physiological/EEG data to generate trained XGBoost models (`.json`) and aggregated CSV datasets.

**Generate the Simple Stress Model**

Input: `/E4`  
Output: `stress_simple_model.json` (required for Phase 2)

```bash
python make_simple_stress_model.py
```

**Generate the EEG Stress Dataset & Model**

Input: `/EEGStress`  
Outputs: `stress_model.json`, `Original_Dataset_Stress.csv`

```bash
python make_stress_model.py
```

**Generate Fatigue & Workload Models (Optional)**

Inputs: `/FAS`, `/WAUC`  
Outputs: `fatigue_model.json`, workload demand models (e.g., `mental_demand_model.json`)

```bash
python make_fatigue_model.py
python make_workload_model.py
```

### Phase 2: Preprocess Mental Workload Data

These scripts require the `stress_simple_model.json` generated in Phase 1.

**Preprocess MW1 Dataset**

Input: `/MentalWorkloadEEG`, `stress_simple_model.json`  
Output: `EEG_Dataset_MW1.csv`

```bash
python preprocess_mw1.py
```

**Preprocess MW2 Dataset**

Input: `/MentalWorkloadEEG`, `stress_simple_model.json`  
Output: `EEG_Dataset_MW2.csv`

```bash
python preprocess_mw2.py
```

### Phase 3: Synthetic Data Generation & Evaluation

Once datasets such as `Original_Dataset_Stress.csv`, `EEG_Dataset_MW1.csv`, etc. exist, run the following:

**Generate Synthetic Stress Data (Correlation-Based)**

Input: `Original_Dataset_Stress.csv`  
Output: `Synthetic_Aggregated_Stress.csv` + plots

```bash
python generate_stress.py
```

**Generate Synthetic Stress Data (GAN-Based)**

Input: `Original_Dataset_Stress.csv`  
Output: `Synthetic_Aggregated_Stress_GAN.csv` + plots

```bash
python GAN.py
```

**Generate Synthetic Mental Workload Data**

Inputs: `EEG_Dataset_MW1.csv`, `EEG_Dataset_MW2.csv`  
Output: Synthetic datasets for MW1/MW2 + plots

```bash
python generate_mw.py
```

**Generate Synthetic SAM Data**

Input: `EEG_Dataset_SAM.csv`  
Output: `Synthetic_Aggregated_SAM.csv` + plots

```bash
python generate_sam.py
```

## Outputs

After Phase 3 completes, the project directory will contain:

- **CSVs:** Original and synthetic aggregated datasets
- **JSONs:** Trained XGBoost models
- **PNGs:** Visualization plots (distribution comparisons, correlation matrices, PCA eigenspectra, classifier performance, etc.)
