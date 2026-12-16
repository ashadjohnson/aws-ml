# D2-L02 · Core Algorithms: Linear Models, Trees, Random Forest, XGBoost, Neural Networks

> **Domain 2 · Tasks 2.1, 2.2** · ~90 minutes · Lab: `D2-L02-LAB`
> Exam scope: MLA-C02 and MLA-C01. Backpropagation maths is **[Advanced]**.

## 1. Lesson overview

The exam expects you to know *how* the workhorse algorithms learn, what their
key hyperparameters do, when each wins, and how they fail. This lesson covers
linear and logistic regression, decision trees, Random Forest, gradient
boosting/XGBoost, k-means, k-nearest neighbours and feed-forward neural
networks, with a decision guide for choosing among them.

## 2. Learning objectives

1. Explain the learning mechanism and loss function of linear regression,
   logistic regression, decision trees, Random Forest, gradient boosting and
   neural networks.
2. Contrast bagging (Random Forest) with boosting (XGBoost).
3. Describe key hyperparameters (regularisation strength, depth, learning
   rate, number of trees, layers/units, dropout) and their effect on
   bias/variance.
4. Choose an algorithm for tabular, text, image and time-series problems
   considering accuracy, interpretability, data size and latency.
5. Train and compare these algorithms with cross-validation.

## 3. Technical foundations

### Linear regression

Predicts `ŷ = w·x + b`, minimising **mean squared error**. Assumes a linear
relationship (after feature engineering). Fast, interpretable coefficients,
sensitive to outliers and multicollinearity. **Regularisation:** L2 (ridge)
shrinks coefficients; L1 (lasso) drives some to zero (feature selection);
elastic net combines both.

### Logistic regression

Models `P(y=1|x) = σ(w·x + b)` with the sigmoid `σ(z) = 1/(1+e^−z)`, trained
with **log loss** (binary cross-entropy). Output is a calibrated-ish
probability; coefficients are log-odds. Linear decision boundary unless you
engineer interactions. Multiclass via softmax.

### Decision trees

Recursively split data on the feature/threshold that most reduces
**impurity** (Gini or entropy for classification, variance/MSE for
regression). Deep trees memorise (high variance); control with `max_depth`,
`min_samples_leaf`, pruning. Handle non-linearity and mixed feature types; no
scaling needed; very interpretable when shallow.

### Random Forest (bagging)

Trains many deep trees on **bootstrap samples** of rows, each split
considering a random subset of features (`max_features`), and averages
predictions. Averaging de-correlated trees reduces variance. Robust,
few hyperparameters, parallel training, out-of-bag error estimate. Usually
slightly less accurate than well-tuned boosting on tabular data, larger models.

### Gradient boosting and XGBoost

Builds trees **sequentially**; each new shallow tree fits the gradient of the
loss (residual errors) of the current ensemble, scaled by a **learning rate**
(`eta`). XGBoost adds second-order gradients, L1/L2 regularisation on leaf
weights (`alpha`, `lambda`), `gamma` (minimum loss reduction to split),
column/row subsampling, native missing-value handling and fast histogram
algorithms. Usually the strongest choice for tabular data.

Key XGBoost hyperparameters:

| Parameter | Effect | Overfitting? |
|---|---|---|
| `num_round` / `n_estimators` | Number of trees | More trees → can overfit; use early stopping |
| `eta` (learning rate) | Shrinks each tree's contribution | Lower eta + more rounds generalises better |
| `max_depth` | Tree complexity | Deeper → overfit |
| `min_child_weight` | Minimum hessian sum in a leaf | Higher → more conservative |
| `subsample`, `colsample_bytree` | Row/column sampling per tree | Lower → less variance |
| `alpha`, `lambda` | L1/L2 on leaf weights | Higher → more regularised |
| `scale_pos_weight` | Weight for positive class | Imbalance handling |
| `objective` | `binary:logistic`, `reg:squarederror`, `multi:softprob`… | — |

### k-nearest neighbours and k-means

**k-NN** (supervised) predicts from the k closest training points — needs
scaling, slow at inference on large data. **k-means** (unsupervised)
alternates assigning points to the nearest of k centroids and recomputing
centroids, minimising within-cluster squared distance — needs scaling and a
chosen k (elbow/silhouette).

### Neural networks

Layers of weighted sums followed by non-linear **activations** (ReLU,
sigmoid, softmax). Trained by **backpropagation** (chain rule computes
gradients) and **gradient descent** variants (SGD with momentum, Adam) over
**mini-batches** for multiple **epochs**. Excel on unstructured data (images:
CNNs; sequences/text: RNNs → Transformers) and very large datasets; need more
data, tuning and compute; less interpretable. Regularise with dropout, weight
decay, early stopping, data augmentation, batch normalisation.

## 4. Detailed explanations

### Choosing an algorithm

| Situation | Good first choice | Why |
|---|---|---|
| Tabular, need explanation of each coefficient | Logistic/linear regression | Interpretable, fast, strong baseline |
| Tabular, best accuracy | XGBoost / LightGBM | Handles non-linearity, interactions, missing values |
| Tabular, robust with little tuning | Random Forest | Few hyperparameters, resistant to overfitting |
| Images, audio, text | Neural networks / pre-trained models / FMs | Learn representations from raw data |
| Very high-dimensional sparse (clicks, recommendations) | Factorization machines, linear models | Efficient with sparse data |
| Segmentation without labels | k-means | Simple, scalable |
| Time-series across many related series | DeepAR (RNN-based), gradient boosting with lag features | Learns across series |

### Bagging vs boosting

| | Bagging (Random Forest) | Boosting (XGBoost) |
|---|---|---|
| Trees built | In parallel, independently | Sequentially, each fixes previous errors |
| Primary effect | Reduces variance | Reduces bias (and variance with regularisation) |
| Base trees | Deep | Shallow |
| Overfitting risk | Low | Higher without early stopping/regularisation |
| Sensitivity to noise/outliers in labels | Lower | Higher |

### Training vs inference cost

Linear models: microseconds per prediction. Tree ensembles: proportional to
trees × depth (thousands of deep trees can be slow; consider fewer trees or
compiled inference). Neural networks: may need GPUs for low latency at scale.

## 5. AWS service architecture

Algorithms map to SageMaker options (D2-L03, D2-L04):

```
Linear/logistic   → Linear Learner (built-in) or scikit-learn in script mode
Random Forest     → scikit-learn container (script mode); RCF is anomaly detection, not Random Forest!
XGBoost           → built-in XGBoost algorithm or XGBoost framework (script mode)
k-means / PCA     → built-in K-Means, PCA
k-NN              → built-in k-NN
Neural networks   → PyTorch / TensorFlow framework containers; JumpStart pre-trained models
```

## 6. Python implementation

Compare algorithms with stratified cross-validation (lab code):

```python
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline

candidates = {
    "logistic": make_pipeline(preprocess, LogisticRegression(max_iter=2000, C=1.0)),
    "tree_depth4": make_pipeline(preprocess, DecisionTreeClassifier(max_depth=4)),
    "random_forest": make_pipeline(preprocess, RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1)),
    "gradient_boosting": make_pipeline(preprocess, HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, early_stopping=True)),
    "mlp": make_pipeline(preprocess, MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-3, early_stopping=True, max_iter=500)),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, model in candidates.items():
    r = cross_validate(model, X, y, cv=cv, scoring=["roc_auc", "average_precision"], return_train_score=True)
    print(f"{name:18s} AUC {r['test_roc_auc'].mean():.3f} ± {r['test_roc_auc'].std():.3f}"
          f"  train-test gap {r['train_roc_auc'].mean() - r['test_roc_auc'].mean():.3f}")
```

The **train–test gap** exposes overfitting: a depth-unlimited tree shows a
large gap; logistic regression shows almost none.

XGBoost with early stopping (`uv pip install -e '.[xgboost]'`):

```python
import xgboost as xgb
model = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=4, subsample=0.8,
                          colsample_bytree=0.8, eval_metric="auc", early_stopping_rounds=50,
                          scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum())
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
print("best iteration", model.best_iteration)
```

## 7. AWS CLI implementation

Retrieve the built-in XGBoost image URI and inspect a training job's
algorithm settings:

```bash
python - <<'EOF'
from sagemaker import image_uris
print(image_uris.retrieve("xgboost", region="us-east-1", version="1.7-1"))
EOF
aws sagemaker describe-training-job --training-job-name <job> \
  --query '{Image:AlgorithmSpecification.TrainingImage,HP:HyperParameters,Metrics:FinalMetricDataList}'
```

## 8. Architecture diagram

```mermaid
flowchart LR
  subgraph Bagging[Random Forest - bagging]
    B1[Bootstrap sample 1] --> T1[Deep tree]
    B2[Bootstrap sample 2] --> T2[Deep tree]
    B3[Bootstrap sample N] --> T3[Deep tree]
    T1 & T2 & T3 --> AVG[Average / vote]
  end
  subgraph Boosting[XGBoost - boosting]
    S1[Tree 1] --> R1[Residuals] --> S2[Tree 2 fits gradient] --> R2[Residuals] --> S3[Tree M] --> SUM[Sum × eta]
  end
```

## 9. Practical engineering scenario

A bank needs a credit-default model. Regulators require explanations for
every declined application; the data science team found XGBoost gives AUC
0.86 vs 0.82 for logistic regression.

**Options.** (1) Use logistic regression with well-engineered features —
directly interpretable, slightly lower accuracy. (2) Use XGBoost with
monotonic constraints (e.g. higher debt never lowers risk) and per-decision
SHAP explanations from SageMaker Clarify, documented in model cards. The team
chooses (2) after compliance review, keeping (1) as a challenger model and
baseline. The exam usually rewards "interpretable model" when the question
stresses explainability *over* accuracy, and "XGBoost" when it stresses
accuracy on tabular data.

## 10. Hands-on lab

`aws-ml-course lab D2-L02-LAB`:

1. Infer problem types and compute baselines for three datasets.
2. Cross-validate logistic regression, decision trees of several depths,
   Random Forest, gradient boosting (XGBoost if installed) and an MLP.
3. Plot (text table) train vs validation scores as tree depth increases —
   see underfitting → overfitting.
4. Fit k-means on customers and choose k by silhouette.
5. Write `output/model_comparison.json`, checked by validation.

## 11. Common mistakes

- Confusing **Random Cut Forest** (anomaly detection) with **Random Forest**.
- Not scaling inputs for k-NN, k-means, SVMs, neural networks, regularised
  linear models.
- Raising XGBoost `num_round` without early stopping.
- Using accuracy to compare models on imbalanced data.
- Choosing a deep network for 5,000 rows of tabular data.

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Logistic regression `ConvergenceWarning` | Unscaled features, too few iterations | Scale; raise `max_iter`; adjust `C` |
| Huge train/validation gap for trees | Too deep / too many rounds | Limit depth, `min_child_weight`, subsample, early stopping |
| Neural network loss stuck | Learning rate too high/low, unscaled data | Scale inputs; tune LR; check labels |
| k-means clusters dominated by one feature | No scaling | Standardise features |

## 13. Certification examination questions

**Q1.** An XGBoost model has 0.99 training AUC and 0.78 validation AUC. Which
TWO changes reduce overfitting? (Choose 2.)

A. Increase `max_depth`.
B. Decrease `eta` and use early stopping.
C. Decrease `subsample` and `colsample_bytree` below 1.0.
D. Increase `num_round` without a validation set.
E. Set `lambda` to 0.

<details><summary>Answer</summary>

**B and C.** Smaller learning rate with early stopping and row/column
subsampling regularise boosting. A and D increase complexity; E removes L2
regularisation.
</details>

**Q2.** A team needs a model whose coefficients directly show how each
feature changes the log-odds of default. Which algorithm?

A. Random Forest
B. Logistic regression
C. Multilayer perceptron
D. k-means

<details><summary>Answer</summary>

**B.** Logistic regression coefficients are log-odds effects. Random Forest
and MLPs need post-hoc explanations; k-means is unsupervised.
</details>

**Q3.** What is the main difference between bagging and boosting?

A. Bagging trains models sequentially; boosting in parallel.
B. Bagging averages independently trained models to reduce variance; boosting trains models sequentially to correct previous errors.
C. Bagging requires neural networks.
D. Boosting cannot be used for classification.

<details><summary>Answer</summary>

**B.** The other statements are false.
</details>

## 14. Knowledge assessment

1. What loss does logistic regression minimise?
2. Why does Random Forest sample features at each split?
3. Name three neural-network regularisation techniques.

<details><summary>Model answers</summary>

1. Log loss (binary cross-entropy).
2. To de-correlate trees so that averaging reduces variance more effectively.
3. Dropout, L2 weight decay, early stopping (also data augmentation, batch
   normalisation, smaller networks).
</details>

Interactive: `aws-ml-course quiz D2-L02`.

## 15. Key takeaways

- Linear/logistic: interpretable baselines; trees: non-linear, no scaling;
  Random Forest: bagging lowers variance; XGBoost: boosting, top tabular
  accuracy with regularisation and early stopping.
- Neural networks for unstructured data and scale.
- Compare candidates with cross-validation and look at the train–test gap.

## 16. Official documentation and references

- XGBoost algorithm: https://docs.aws.amazon.com/sagemaker/latest/dg/xgboost.html
- XGBoost hyperparameters: https://docs.aws.amazon.com/sagemaker/latest/dg/xgboost_hyperparameters.html
- Linear Learner: https://docs.aws.amazon.com/sagemaker/latest/dg/linear-learner.html
- k-NN algorithm: https://docs.aws.amazon.com/sagemaker/latest/dg/k-nearest-neighbors.html
- XGBoost documentation (parameters): https://xgboost.readthedocs.io/en/stable/parameter.html
- scikit-learn ensembles: https://scikit-learn.org/stable/modules/ensemble.html
