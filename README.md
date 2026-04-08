# Titanic — Kaggle Competition

Binary classification task: predict passenger survival on the Titanic.  
Dataset from [Kaggle: Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic).

---

## Project structure

```
titanic/
├── titanic.ipynb        # Main notebook
├── titanic_files/       # Raw data (not tracked in git — download from Kaggle)
│   ├── train.csv
│   ├── test.csv
│   └── gender_submission.csv
└── README.md
```

---

## Setup

```bash
python -m venv titanic_venv
source titanic_venv/bin/activate
pip install pandas numpy matplotlib seaborn scikit-learn xgboost catboost
```

Download the data from Kaggle and place the CSVs in `titanic_files/`.

---

## Approach

### 1. Exploratory Data Analysis
Key findings:
- Females survived at a much higher rate than males
- 1st class passengers had significantly higher survival rates
- Young children (< 12) were more likely to survive

### 2. Feature Engineering

| Feature | Description |
|---|---|
| `Title` | Extracted from name (`Mr`, `Mrs`, `Miss`, `Master`, `Rare`) — used to impute missing ages |
| `IsChild` | Binary flag for passengers under 12 |
| `FamilySize` | `SibSp + Parch + 1` |
| `FamilyBucket` | Grouped family size: `Alone`, `Small` (2–4), `Large` (5+) |
| `IsAlone` | Binary flag for solo travellers |
| `LogFare` | Log-transformed per-passenger fare (splits shared tickets evenly) |
| `HasCabin` | Binary flag for cabin presence |
| `CabinDeck` | First letter of cabin (deck level) |

Missing values:
- **Age**: imputed with median per `Title` group (train set only)
- **Fare**: imputed with median per `Pclass` (train set only)

### 3. Model Selection

Nine base models tuned with `GridSearchCV` (5-fold stratified CV):

- Logistic Regression
- Decision Tree
- Random Forest
- Extra Trees
- AdaBoost
- XGBoost
- CatBoost
- SVM
- KNN

### 4. Ensemble Strategy

**Disagreement analysis** — pairwise prediction disagreement rate heatmap is used to assess how much models differ from each other, which is a key indicator of ensemble potential.

**Voting** — soft and hard `VotingClassifier` using all 9 tuned models.
- *Hard voting*: majority class vote
- *Soft voting*: averages predicted probabilities — generally more accurate when models are well calibrated

**Stacking** — `StackingClassifier` using the top 3 models by CV accuracy as base learners, with two meta-learners compared:
- Logistic Regression
- XGBoost

The meta-learner is trained on out-of-fold (OOF) predictions from the base models, avoiding data leakage.

The best ensemble (by CV accuracy) is refit on the full training set and used for the final submission.

---

## Results

| Stage | Best CV Accuracy |
|---|---|
| Single model | see notebook |
| Voting | see notebook |
| Stacking | see notebook |

---

## Submission

The final predictions are saved to `titanic_files/submission.csv` and can be submitted directly to Kaggle.
