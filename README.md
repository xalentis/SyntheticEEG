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

