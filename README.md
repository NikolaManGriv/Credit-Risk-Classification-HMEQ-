# Credit Risk Classification (HMEQ)

Project completed for the **Diploma in Data Science, Machine Learning and its Applications** (2026 edition), *Introduction to Machine Learning* course, Lab 2.

We tackle a **binary supervised classification** problem: predicting whether an applicant for a home equity loan will default, based on their credit and asset data. The focus is not only on training models but on the whole process: understanding the asymmetric cost of errors, tuning hyperparameters with cross-validation, and choosing the optimization metric that fits the business problem.

## Authors

Group 14:
- María José Kanagusuku
- Nicolás Uriel Mansutti
- Rafael Andrés Pignata
- María Valeria Sieyra

## Data source

HMEQ (Home Equity) dataset, provided by the course: [`loan_data.csv`](https://github.com/DiploDatos/IntroduccionAprendizajeAutomatico). ~5,960 records, with a binary target variable `TARGET` (0 = good client, 1 = default) and imbalanced classes (~83% / 17%).

## The asymmetric cost of errors

Before training any model, we noted that not all errors cost the bank the same:

- **False negative** (approving someone who will default): a direct financial loss.
- **False positive** (rejecting a good client): an opportunity cost and reputational damage.

This asymmetry guided every metric choice. **Accuracy is misleading** on an imbalanced dataset (a model that never predicts default is already ~83% accurate), so we prioritized **recall** and **F1-score** according to the business goal.

## Methodology

1. **Linear model (`SGDClassifier`):** first with default hyperparameters, then with `GridSearchCV` (5-fold) optimizing for different metrics.
2. **Decision tree (`DecisionTreeClassifier`):** the same process, also comparing all attributes vs. a reduced subset, and wide vs. restrictive hyperparameter search spaces.
3. **Final selection** of two models with different risk profiles, instead of a single "best model".

## Main findings

**The default linear model, optimized for accuracy, is useless in practice.** Because the dataset is imbalanced, the classifier learns to always predict "good client" and reaches 83% accuracy without detecting a single default (precision, recall and F1 all at 0).

![Confusion matrix — default linear model](images/baseline_confusion_matrix.png)

Optimizing for **pure recall** falls into the opposite extreme: it detects 100% of defaults, but only by rejecting practically everyone (accuracy ~17%), so it isn't a usable model either.

**The unrestricted decision tree overfits severely** (training accuracy = 1.0; it memorized the 1483 training cases). Tuning the hyperparameters (maximum depth, minimum samples per leaf, `class_weight='balanced'`) was key to getting a model that generalizes.

**There is no single "best model"**: it depends on the bank's risk appetite. We selected two decision trees optimized for F1, each representing a different strategy:

| Model | Test accuracy | Test precision | Test recall | Test F1 | Defaults detected |
|---|:---:|:---:|:---:|:---:|:---:|
| SGDClassifier (optimized for recall) | 0.167 | 0.167 | 1.00 | 0.286 | 62 of 62 |
| Tree — conservative strategy | 0.717 | 0.350 | 0.807 | 0.488 | 50 of 62 |
| Tree — balanced strategy | 0.787 | 0.421 | 0.726 | 0.533 | 45 of 62 |

Confusion matrix of the final model (conservative strategy, which minimizes the bank's direct losses), on train and test:

![Final model confusion matrix — train](images/final_model_confusion_train.png)
![Final model confusion matrix — test](images/final_model_confusion_test.png)

Train and test metrics were similar for both final models, which indicates good generalization and rules out overfitting. The 5-fold cross-validation used in the hyperparameter search reinforces this.

## Tools

`pandas`, `numpy`, `scikit-learn` (`SGDClassifier`, `DecisionTreeClassifier`, `GridSearchCV`, stratified `train_test_split`, classification metrics), `matplotlib`, `seaborn`.

## Repository structure

```
.
├── README.md
├── notebook.ipynb
├── requirements.txt
└── images/
    ├── baseline_confusion_matrix.png
    ├── final_model_confusion_train.png
    └── final_model_confusion_test.png
```

## How to reproduce

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

The notebook downloads the dataset automatically from the Diploma repository, so no local files are needed.
