# Data

The dataset is **not included** (31 MB). Download it from Zenodo:

- **Mental Health Dataset** — https://doi.org/10.5281/zenodo.11203863
- License: Creative Commons Attribution 4.0 International (CC BY 4.0)
- Also published on Kaggle as "Mental Health Dataset" (bhavikjikadara).

Save the file here as:

```
data/mental_health_dataset.csv
```

292,364 rows × 17 columns. Note: ignoring `Timestamp`, about two-thirds of the rows repeat another
row's answers exactly; the notebook handles this with a group-aware train/test split.
