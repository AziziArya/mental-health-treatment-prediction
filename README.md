<div align="center">

# 🧠 Mental Health Treatment Prediction

**Which survey answers go with seeking mental-health treatment?** Chi-square tests with effect sizes, a leakage check,
12 machine-learning models and 3 Keras neural networks on 292k survey rows — and what the models really learn.

[![tests](https://github.com/AziziArya/mental-health-treatment-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/AziziArya/mental-health-treatment-prediction/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

<img src="docs/social-preview.png" alt="Mental Health Treatment Prediction — overview" width="760">

</div>

## ✨ At a glance

| | |
|---|---|
| **Best model** | CatBoost — test ROC-AUC **0.879**, accuracy 78.5 %, F1 0.803 |
| **Honest evaluation** | group split: identical answer rows never appear in both train and test |
| **Key finding** | the data holds only **201** distinct answer profiles; a simple profile-rate lookup matches the best model |
| **Try it** | `streamlit run app/streamlit_app.py` (see Demo below) |

## 🖥️ Demo

<img src="docs/figures/app_demo.png" alt="Streamlit demo app" width="520">

An interactive Streamlit app: fill in the inputs, get the model's probability and prediction.

```bash
pip install -r requirements-app.txt
# once: run notebooks/mental_health_treatment_prediction.ipynb (about 30 min on CPU) — it saves models/best_model.joblib
streamlit run app/streamlit_app.py
```

## 🔍 How it works

```mermaid
flowchart LR
A["292,364 survey rows"] --> B["Cleaning<br/>missing values · answer keys"]
    B --> C["EDA + statistical tests"]
    B --> D["Pipeline<br/>one-hot"]
    D --> E["12 ML models + 3 Keras MLPs"]
    E --> F["Group CV ROC-AUC<br/>→ best model"]
    F --> G["Test set once · predict CLI · Streamlit app"]
```

> 🇮🇷 خلاصه‌ی فارسی در [انتهای همین فایل](#فارسی) آمده است.

## Results

Evaluation uses a **group split**: rows with identical answers always land on the same side,
so no test row has an exact copy in the training set. That gives 232k training and 58k test rows.

| model | group-CV ROC-AUC | test accuracy | test F1 | test ROC-AUC |
|---|---|---|---|---|
| **CatBoost** (selected) | **0.879 ± 0.0002** | 0.785 | 0.803 | 0.879 |
| LightGBM | 0.879 | 0.785 | 0.804 | 0.879 |
| DL Model 3 (Regularized MLP) | – | 0.785 | 0.802 | 0.878 |
| XGBoost | 0.871 | 0.783 | 0.803 | 0.869 |
| Logistic Regression | 0.790 | 0.716 | 0.728 | 0.789 |
| *Profile-rate lookup (6 columns, no ML)* | – | 0.785 | 0.805 | 0.879 |

All rows: [results/model_comparison.csv](results/model_comparison.csv).

## Key findings

1. **Duplicates did not inflate the results.** Ignoring `Timestamp`, 66.6 % of rows repeat
   another row's answers. With the first version's random split, 80.8 % of test rows had an exact
   copy in training. But a group split (0 % overlap) gives the same ROC-AUC, because thousands
   of answer patterns appear with *both* labels, so memorising them does not help.
2. **What predicts treatment:** family history (Cramér's V 0.36), awareness of care options
   (0.29), country (0.26) and gender (0.18; 69 % of women vs 46 % of men report treatment).
3. **The "symptom" columns carry no information.** Growing stress, mood swings, days indoors,
   coping struggles and the rest have Cramér's V ≤ 0.01. The 290k rows come from only
   **201 profiles** of six survey columns (gender, country, self-employed, family history,
   mental-health interview, care options). Within each profile, the symptom columns are spread
   almost evenly. A lookup table of each profile's treatment rate gives **exactly the same
   result as the best model** (ROC-AUC 0.8787, accuracy 0.7852), so the models learn nothing
   beyond those six columns. The symptom columns were most likely generated synthetically.

![Effect size per column](docs/figures/cramers_v.png)

## Changes compared with the first version of this project

- **Leakage check and group split.** Duplicates were removed *before* `Timestamp` was dropped,
  so 194k near-duplicates stayed. This version measures their effect and evaluates without any
  train/test overlap.
- **Deep-learning validation no longer uses the test set**; validation comes from the training data.
- **Effect sizes (Cramér's V) and Bonferroni correction**: with 290k rows almost everything is
  "significant", so effect size is what matters.
- **The profile-lookup baseline**, which shows the real information content of the data.
- The full list of 12 ML models (Bernoulli NB instead of Gaussian NB, because every feature is binary).

## Project contents

```
notebooks/mental_health_treatment_prediction.ipynb   full analysis (executed, with outputs)
src/mh_treatment/
  data.py      load, fill missing self_employed, answer key for the group split, one-hot encoding
  predict.py   predict for new survey rows with the saved model
results/model_comparison.csv
docs/figures/  treatment rates, Cramér's V, ROC + confusion matrix, feature importance, model comparison, DL curves
tests/         pytest (uses a small generated CSV)
data/README.md where to download the dataset (Zenodo, CC BY 4.0)
```

## How to run

```bash
git clone https://github.com/AziziArya/mental-health-treatment-prediction.git
cd mental-health-treatment-prediction
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

1. Download the dataset to `data/mental_health_dataset.csv`
   ([data/README.md](data/README.md)).
2. `jupyter notebook notebooks/mental_health_treatment_prediction.ipynb` → Run All
   (about 20 minutes on CPU). This saves `models/best_model.joblib` (CatBoost).
3. `python -m mh_treatment.predict --csv answers.csv` for new rows (same columns as the dataset).

Tests: `pip install -r requirements-dev.txt`, then `pytest -q` (5 tests; no dataset needed).

## Limitations

- The informative part of the data is only 201 respondent profiles. The sample is about 82 % male
  and mostly from the United States.
- The target is *self-reported* treatment, not a diagnosis. This is an educational project, not a
  clinical tool.
- SVM and KNN were trained on a 20,000-row sample because the full set is too slow for them.
- Run on Linux CPU (Python 3.13, scikit-learn 1.9, TensorFlow 2.22); not tested on Windows.

## Data and license

Dataset: *Mental Health Dataset*, Zenodo, DOI
[10.5281/zenodo.11203863](https://doi.org/10.5281/zenodo.11203863) — CC BY 4.0 (not included in
the repository). Code: see [LICENSE](LICENSE).

## 👤 Author

**Arya Azizi** — AI & ML engineer · [aryahub.ir](https://aryahub.ir) · [GitHub](https://github.com/AziziArya)

If this project is useful to you, a ⭐ helps others find it.

## License

Code: [MIT](LICENSE) © Arya Azizi. The dataset is not included; it is licensed CC BY 4.0 by its authors (see `data/README.md`).

---

<a id="فارسی"></a>

## فارسی

**پیش‌بینی مراجعه برای درمان سلامت روان.** روی داده‌ی ۲۹۲ هزار ردیفی یک نظرسنجی، EDA، آزمون‌های
آماری، بررسی نشت داده، ۱۲ مدل یادگیری ماشین و ۳ مدل یادگیری عمیق اجرا شد.

- **نتیجه:** بهترین مدل‌ها CatBoost و LightGBM هستند، با دقت ۷۸.۵٪، F1 برابر ۰.۸۰ و ROC-AUC برابر
  ۰.۸۷۹. ارزیابی با تقسیم گروهی انجام شد، بدون هیچ همپوشانی بین train و test.
- **تکراری‌ها:** دوسوم ردیف‌ها فقط در زمان ثبت فرق دارند. آزمایش نشان داد این تکرارها نتیجه را
  بزرگ نکرده بودند.
- **یافته‌ی اصلی:** کل داده فقط از ۲۰۱ «پروفایل» (جنسیت، کشور، سابقه‌ی خانوادگی و …) ساخته شده است.
  ستون‌های «نشانه» مثل استرس و نوسان خلق تصادفی‌اند و هیچ اطلاعاتی ندارند. یک جدول ساده‌ی نرخ
  هر پروفایل دقیقاً همان نتیجه‌ی بهترین مدل را می‌دهد.
- **مهم‌ترین عوامل:** سابقه‌ی خانوادگی، آگاهی از گزینه‌های مراقبت، کشور و جنسیت.
- **محدودیت:** این پروژه آموزشی است و ابزار تشخیص نیست.
