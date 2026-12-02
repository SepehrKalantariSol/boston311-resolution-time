# How long will a Boston 311 request take?

Predicting the resolution time (in days) of Boston 311 Public Works service requests from information known when the request is opened. This is a supervised regression project in Python and scikit-learn.

## Data

- **Source:** 311 Service Requests – Boston 2021 (Kaggle, doshiharmish), originally published by the City of Boston on Analyze Boston
- **Licence:** Open Data Commons Public Domain Dedication and Licence (ODC-PDDL)
- `data/boston311_2021_clean_5000.csv`: the cleaned modelling sample (5,000 resolved Public Works requests, 12 columns), produced by Step 3 of the notebook
- The raw file (`og_311_ServiceRequest_2021.csv`, 273,951 rows, about 131 MB) is not included because it is over GitHub's file size limit. Download it from the source above.

## Approach

1. **Cleaning:** keep closed Public Works requests whose closure reason says "Resolved"; build the target `resolution_days` = `closed_dt` − `open_dt`; remove leakage columns, IDs, free text and default coordinates; sample 5,000 rows.
2. **Exploratory data analysis:** target distribution, group medians, correlation, data quality and outliers.
3. **Models:** mean baseline, Linear Regression, KNN (scaled in a pipeline), Decision Tree and Random Forest, compared with 5-fold cross-validation on the training set.
4. **Tuning:** `GridSearchCV` and `RandomizedSearchCV` for the Random Forest; a depth curve for the Decision Tree.
5. **Final test:** a single use of the 20% hold-out set.

## Results (test set, 1,000 requests)

| Model | MAE (days) | RMSE | R² |
|---|---|---|---|
| Mean baseline | 6.12 | 13.86 | 0.00 |
| Linear Regression | 5.96 | 12.95 | 0.13 |
| KNN (scaled) | 4.16 | 14.34 | −0.07 |
| Decision Tree (tuned) | 4.27 | 17.70 | −0.63 |
| Random Forest (default) | 3.63 | 13.19 | 0.09 |
| **Random Forest (tuned)** | **3.63** | **12.81** | **0.15** |

The tuned forest has about 41% less error than the baseline, but R² stays low because the slowest requests are under-predicted. The most important features are `queue`, `open_hour` and `open_month`.

## How to run

The notebook was written and run in **Google Colab**.

1. Put `og_311_ServiceRequest_2021.csv` in `MyDrive/CMP6202/datasets/` on Google Drive, or change `DATA_PATH` in the setup cell.
2. Open `boston311_resolution_time.ipynb` in Colab and run all cells. The notebook mounts Google Drive in the setup cell.
3. Running locally instead: use Python 3.13, run `pip install -r requirements.txt` (the package versions used in Colab), remove the `google.colab` lines and point `DATA_PATH` to the folder that holds the data.

`random_state=42` is used for the sample, the split and the models, so the results can be reproduced.

## Use of generative AI

Claude (Anthropic) was used to help find candidate datasets and to help write and debug the code. Every step and output was run and checked in Google Colab.
