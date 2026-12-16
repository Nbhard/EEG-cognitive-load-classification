import os
import numpy as np
import pandas as pd
import mne
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut, cross_val_score

from src.data import load_dataset
from src.features import band_power_features, global_band_features, normalise

mne.set_log_level("WARNING")
DATA_DIR = "physionet.org/files/eegmat/1.0.0/"
SEED = 0

X, y, groups, ch_names = load_dataset(DATA_DIR)
F = band_power_features(X)
print(f"{len(np.unique(groups))} subjects, {len(y)} windows, {F.shape[1]} features")

models = {
    "Dummy (majority)": DummyClassifier(strategy="most_frequent"),
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
    "Random forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
}
logo = LeaveOneGroupOut()

rows = []
def run(setting, name, feats, label=None):
    sc = cross_val_score(models[name], feats, y, groups=groups, cv=logo, scoring="accuracy")
    rows.append(dict(setting=setting, model=label or name, mean_acc=sc.mean(),
                     sd=sc.std(), min=sc.min(), max=sc.max()))
    print(rows[-1])

for name in models:
    run("uncalibrated", name, F)

run("uncalibrated", "Logistic regression", global_band_features(F, ch_names),
    label="Logistic regression (4 global band features)")

for mode in ["pooled", "rest"]:
    Fn = normalise(F, y, groups, mode)
    for name in ["Logistic regression", "Random forest"]:
        run(f"{mode} baseline", name, Fn)

os.makedirs("results", exist_ok=True)
pd.DataFrame(rows).round(3).to_csv("results/results_table_reproduced.csv", index=False)
print("saved results/results_table_reproduced.csv")
