# Classifying cognitive load from EEG band power: does it generalise to new people?

A small, end-to-end machine learning project on public EEG data. The question: **can simple band-power features distinguish rest from mental arithmetic, and does a model trained on some people work on someone it has never seen?**

I built this to practise careful evaluation of physiological-signal classifiers (subject-wise cross-validation, baselines, permutation testing), not to chase a high accuracy score. It is a learning project, and the limitations are listed below.

## Data

[EEG During Mental Arithmetic Tasks](https://physionet.org/content/eegmat/1.0.0/) (PhysioNet; Zyma et al., *Data*, 2019). 36 subjects, 19 scalp electrodes (10-20 system), 500 Hz. Each subject has a resting recording and a recording during serial subtraction. The released recordings were already artifact-cleaned by the dataset authors (ICA), and the files are band-passed at 0.5-45 Hz.

The data is not included in this repo. Download it with `bash download_data.sh`.

## Method

- Dropped the two non-scalp channels (ear reference difference, ECG), leaving 19 EEG channels.
- Used 60 s per condition: the task recordings are about 62 s long, so I took the **last 60 s of rest** to keep the classes balanced.
- Cut each recording into 4 s windows: 1080 windows (540 rest, 540 task) from 36 subjects.
- Features: log10 band power (delta 1-4, theta 4-8, alpha 8-13, beta 13-30 Hz; Welch PSD) per channel, giving 76 features per window.
- Models: majority-class dummy, logistic regression, RBF SVM, random forest (scaling inside the pipeline).
- **Evaluation: leave-one-subject-out cross-validation.** All windows from a person are held out together, so the score answers "does this work on a new person?". Random window-level splits would leak subject identity and inflate results.
- Significance: permutation test with labels shuffled within subject (100 permutations).

## Results

Accuracy, mean over 36 held-out subjects (classes are balanced within each subject, so accuracy is balanced accuracy):

| Setting | Model | Mean | SD | Min | Max |
|---|---|---|---|---|---|
| Uncalibrated | Dummy (majority) | 0.500 | 0.000 | 0.500 | 0.500 |
| Uncalibrated | Logistic regression | 0.646 | 0.124 | 0.467 | 0.900 |
| Uncalibrated | SVM (RBF) | 0.646 | 0.158 | 0.333 | 1.000 |
| Uncalibrated | Random forest | 0.671 | 0.164 | 0.333 | 0.967 |
| Uncalibrated | Logistic regression, 4 global band features | 0.594 | 0.154 | 0.200 | 0.900 |
| Per-subject baseline (pooled) | Logistic regression | 0.739 | 0.181 | 0.300 | 1.000 |
| Per-subject baseline (pooled) | Random forest | 0.777 | 0.165 | 0.200 | 1.000 |
| Per-subject baseline (rest) | Logistic regression | 0.726 | 0.175 | 0.333 | 0.967 |
| Per-subject baseline (rest) | Random forest | 0.801 | 0.160 | 0.433 | 1.000 |

The headline number is the **uncalibrated 0.65**. The "baseline" rows subtract each person's own mean features first, which assumes a calibration recording from every new user (see limitations).

### Findings

**1. Above chance, but modest.** Logistic regression scores 0.646 against 0.498 for shuffled labels (permutation p ≈ 0.01 with 100 permutations, the smallest value the test can give). Differences between the three real models are within noise at this sample size, so I do not claim one is better.

![Permutation test](results/permutation_test.png)

**2. Large differences between people.** Accuracy ranges from 0.47 to 0.90 across subjects for logistic regression; only one subject is strictly below chance, but about ten sit at or near 0.5.

![Per-subject accuracy](results/per_subject_accuracy.png)

**3. Much of the failure looks like baseline shift, not absence of an effect.** For several of the weakest subjects the model labelled almost every window as the same class (for example subjects 13, 20, 18 and 19 were predicted as one class for all or nearly all windows). Subtracting each person's own baseline raised mean accuracy by roughly 0.08-0.13. A smaller group (for example subjects 5 and 12) had mixed predictions near chance, which looks more like a weak effect. Baseline correction did not fix everyone: the worst-subject score got lower (down to 0.20-0.30), suggesting a few people's EEG changed in the opposite direction from the group.

**4. The group-level physiology is consistent and well known.** Task-minus-rest differences were tested per subject (paired, FDR-corrected across 76 features): 34 of 76 features survived. Alpha power fell during arithmetic, most strongly at parietal and central sites (for example alpha at Pz fell in 29 of 36 subjects, at C4 and O1 in 31 of 36), consistent with alpha suppression under mental effort. Frontal theta at Fp1 rose in 26 of 36 subjects, but that electrode is near the eyes, so I would not claim a clean frontal-theta effect.

So the within-person task effect is consistent across people, but between-person differences in baseline power are larger than the effect, which is why cross-subject accuracy is only moderate.

**5. Coefficients are not reliably interpretable.** Neighbouring electrodes get opposite-signed weights (the features are highly correlated), so the heatmap is shown for transparency only. The subject-level tests above are the better guide to which features differ.

![Coefficients](results/coefficients.png)

Averaging each band over all channels (4 features) gave 0.594 vs 0.646 with all 76, a small gap given the sample size.

## Limitations

- **Small sample:** 36 subjects, so all estimates are noisy; model differences of about 0.03 are not meaningful.
- **Rest and task are separate recordings**, and the rest data comes from the end of a longer recording, so some of the difference could reflect recording state or drift rather than the task alone.
- **Calibrated results are optimistic:** per-subject baselines are computed using windows that are also in the test set, and the "pooled" version needs a balanced mix of both conditions. Treat them as upper bounds.
- **Several analysis choices were examined on the same data** (models, normalisations, feature sets), so the best-looking row is partly selected. I report all rows.
- The task (serial subtraction) measures **cognitive load**, not sustained attention, and no hyperparameters were tuned.
- Only band power from a single modality; no HRV, pupillometry or other signals.

## Reproducing

```bash
pip install -r requirements.txt
bash download_data.sh          # ~72 EDF files from PhysioNet
python run_analysis.py         # results table (about 1 minute)
```

`run_analysis.py` reproduces the table above and writes `results/results_table_reproduced.csv`. The exploratory figures, the permutation test, per-subject diagnostics, the subject-level feature tests and the coefficient plot are in `notebooks/01_exploration.ipynb` (originally run in Google Colab from the repository root).

## Structure

```
src/data.py            loading, windowing
src/features.py        band power, per-subject baseline normalisation
run_analysis.py        full results table, leave-one-subject-out
notebooks/             exploration, figures, statistics
results/               figures and results table
```

## Possible next steps

Add physiological signals recorded alongside EEG, test whether "good" vs "bad" counters (labelled in the dataset) differ in classifiability, try a model that learns subject-invariant features, and evaluate on a second dataset.
