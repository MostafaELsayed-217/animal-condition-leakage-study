# Animal Condition Risk Classification: A Data Leakage Case Study

MLP classifier that predicts whether an animal's condition is dangerous, based on the animal type and five symptoms.

**Key finding:** a 100% cross-validation score was caused by repeated symptom records leaking across folds.

## Dataset
[Animal Condition Classification Dataset](https://www.kaggle.com/datasets/gracehephzibahm/animal-disease) (Kaggle)

## Code
[Animal Condition Classification Dataset](https://www.kaggle.com/code/mostafaelsayed7/animal-condition-classification) (Kaggle)

- 871 raw records, 839 after removing missing values and duplicates
- Highly imbalanced: 819 dangerous, 20 non-dangerous
- The 20 non-dangerous rows contain only 10 unique symptom sets, repeated under different animals

## Method
- Text normalization, then duplicate removal
- One-hot encoding inside a scikit-learn pipeline
- MLPClassifier compared with a majority-class baseline
- Stratified 5-fold CV vs. StratifiedGroupKFold (grouped by symptom set)

## Results

| Evaluation | Balanced accuracy | Non-dangerous detected |
|---|---|---|
| Baseline | 50% | 0 / 20 |
| MLP, stratified CV (leaky) | 100% | 20 / 20 |
| MLP, group-aware CV | 57% | 3 / 20 |

## Conclusion
The model does not generalize reliably to unseen symptom sets. The dataset needs many more unique non-dangerous cases before this can be used for prediction.

## Tools
Python, pandas, scikit-learn
