# Bank Term Deposit Subscription Prediction

A binary classification project that uses **Logistic Regression** to predict whether a bank customer will subscribe to a term deposit (fixed deposit) based on customer details, financial information, and marketing campaign interaction data.

## Project Objective

Predict the target variable `y`:

- `yes` — the customer subscribed to a term deposit.
- `no` — the customer did not subscribe.

The task is a **binary classification problem**.

## Dataset

The project uses the Bank Marketing dataset (`bank-additional-full`), loaded from a semicolon-separated CSV file.

- Initial dataset shape: **41,199 rows × 21 columns**
- Features: **20**
- Target: **1** (`y`)
- Rows after removing missing values and duplicate records: **41,177**

The dataset contains customer attributes and campaign/economic information, including:

- **Customer information:** `age`, `job`, `marital`, `education`
- **Financial/product information:** `default`, `housing`, `loan`
- **Contact and campaign information:** `contact`, `month`, `day_of_week`, `duration`, `campaign`, `pdays`, `previous`, `poutcome`
- **Economic indicators:** `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed`
- **Target:** `y`

> The CSV is read in the notebook using `sep=';'`. Add the dataset file to your local project before running the notebook, and update the file path in the loading cell if needed.

## Workflow

### 1. Exploratory Data Analysis (EDA)

- Inspected dataset dimensions, columns, data types, and descriptive statistics.
- Checked missing values and duplicate records.
- Examined numerical features using box plots to observe possible outliers.
- Checked the target distribution to understand class imbalance.

### 2. Data Cleaning and Preprocessing

- Removed rows containing missing values using `dropna()`.
- Identified and removed duplicate records using `drop_duplicates()`.
- Converted categorical columns into numerical values using `LabelEncoder`.

### 3. Class Distribution

The cleaned target distribution was:

| Class | Meaning | Records | Share |
|---|---|---:|---:|
| `0` | No subscription | 36,538 | 88.73% |
| `1` | Subscription | 4,639 | 11.27% |

The target is imbalanced, with substantially fewer subscription cases. To account for this during training, the model uses `class_weight='balanced'`.

### 4. Feature Selection and Data Splitting

- Separated the independent features (`X`) from the target (`y`).
- Split the data into training and testing sets using an **80:20** ratio.
- Used `random_state=42` for reproducibility.
- Used `stratify=y` to preserve the target-class proportions in both sets.

### 5. Feature Scaling and Model Training

Built a Scikit-learn pipeline containing:

1. `StandardScaler()` - standardizes numerical feature values.
2. `LogisticRegression(class_weight='balanced')` - trains the binary classification model while applying class weights to address the target imbalance.

Using a pipeline ensures that the scaler is fitted on the training data and then applied consistently to the test data.

### 6. Model Evaluation

The model was evaluated on the held-out test set using Accuracy, Precision, Recall, F1-Score, and ROC-AUC.

| Metric | Result |
|---|---:|
| Accuracy | **85.75%** |
| Precision | **43.55%** |
| Recall | **89.55%** |
| F1-Score | **58.60%** |
| ROC-AUC (as calculated in the notebook) | **0.8741** |

**Note on ROC-AUC:** The notebook currently passes hard class predictions (`y_pred`) to `roc_auc_score`. For the standard ROC-AUC calculation, use the model's predicted probabilities instead:

```python
y_prob = model.predict_proba(x_test)[:, 1]
roc_auc_score(y_test, y_prob)
```

The reported ROC-AUC value above is retained exactly as produced by the current notebook; it should not be interpreted as the probability-based ROC-AUC until recalculated.

## Key Learning Outcomes

- Practised an end-to-end supervised Machine Learning workflow.
- Explored and cleaned a real-world banking dataset.
- Worked with categorical feature encoding and feature scaling.
- Understood how class imbalance can affect classification performance.
- Learned why Accuracy alone may not be sufficient for an imbalanced classification problem.
- Evaluated the trade-off between Precision and Recall.

## Technologies and Libraries

- Python
- Jupyter Notebook
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## How to Run

1. Clone or download this repository.
2. Install the required libraries:

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   ```

3. Place the Bank Marketing CSV dataset in the project directory.
4. Open the notebook:

   ```bash
   jupyter notebook
   ```

5. Run `Logistic_regression_Problem_Banking_dataset_2nd_Model.ipynb` cell by cell.

> Update the CSV path in the notebook to match where you store the dataset. The notebook currently uses a Google Colab-style `/content/` path.

## Important Considerations

- **Class imbalance:** The model uses balanced class weights, but the precision/recall trade-off should be considered in the context of the bank's business objective.
- **Feature availability:** The dataset includes `duration`, which represents the duration of the current marketing call. If the goal is to predict subscription *before* making the call, this feature would not yet be available and should be excluded to avoid using post-contact information.
- **Encoding:** The notebook applies `LabelEncoder` to each object column. For a more robust production workflow, consider using `OneHotEncoder` for nominal categorical features and fitting all preprocessing steps inside a `ColumnTransformer` pipeline.
- **Evaluation:** Recalculate ROC-AUC using predicted probabilities, and consider reviewing the confusion matrix and precision-recall curve when refining the model.

## Project Status

Completed as a hands-on Machine Learning learning project. Further improvements can include hyperparameter tuning, threshold optimization, cross-validation, and a more comprehensive preprocessing pipeline.

---

