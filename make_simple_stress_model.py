import numpy as np
import pandas as pd
import xgboost as xgb
import warnings
from pathlib import Path
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

warnings.simplefilter(action="ignore", category=FutureWarning)
np.random.seed(42)

DATA_DIR = Path("E4")
BASELINE_DIR = DATA_DIR / "baseline"
LOAD_DIR = DATA_DIR / "cognitive_load"
OUTPUT_MODEL = Path("stress_simple_model.json")
FEATURES = ["HR", "HRV"]


def load_data() -> pd.DataFrame:
    all_dfs = []
    baseline_files = list(BASELINE_DIR.glob("*_baseline.csv"))
    for f in baseline_files:
        df = pd.read_csv(f)
        df["Stress"] = 0
        all_dfs.append(df)

    load_files = list(LOAD_DIR.glob("*_load.csv"))
    for f in load_files:
        df = pd.read_csv(f)
        df["Stress"] = 1
        all_dfs.append(df)
        
    if not all_dfs:
        return pd.DataFrame()

    full_dataset = pd.concat(all_dfs, ignore_index=True)
    full_dataset = full_dataset.dropna(subset=FEATURES + ["Stress"])
    return full_dataset


def main():
    dataset = load_data()
    if dataset.empty:
        return

    X = dataset[FEATURES]
    y = dataset["Stress"].astype(int)
    
    model_gs = xgb.XGBClassifier(random_state=42, eval_metric="logloss")
    
    param_grid = dict(
        max_depth=[2, 3, 4, 5, 6, 8],
        n_estimators=[50, 100, 200, 300, 500],
        learning_rate=[0.01, 0.05, 0.1, 0.2],
        subsample=[0.5, 0.7, 0.9, 1.0],
        colsample_bytree=[0.5, 0.7, 0.9, 1.0],
    )
    
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    random_search = RandomizedSearchCV(
        model_gs, 
        param_distributions=param_grid, 
        n_iter=100,
        n_jobs=-1,
        cv=kfold, 
        verbose=1,
        scoring="roc_auc",
        random_state=42
    )
    
    grid_result = random_search.fit(X, y)
    best_params = grid_result.best_params_
    final_model = xgb.XGBClassifier(
        **best_params,
        random_state=42,
        eval_metric="logloss"
    )
    
    final_model.fit(X, y) # Best Score (AUC): 0.6759
    final_model.save_model(OUTPUT_MODEL)


if __name__ == "__main__":
    main()