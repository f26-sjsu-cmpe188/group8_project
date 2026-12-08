# Obesity Risk Prediction

## Project Overview

This project uses machine-learning models to predict whether a person is classified as obese based on health, eating, physical-activity, and lifestyle information.

The original dataset contains seven obesity-risk categories. For the main machine-learning experiment, these labels are converted into a binary target:

```text
1 = Obesity_Type_I, Obesity_Type_II, or Obesity_Type_III
0 = all other risk categories
```

The project compares three model families:

- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest

## Dataset

The original dataset is `data/11_obesity_risk_levels_train.csv`.

It contains 1,794 observations and 17 columns, including the original target `NObeyesdad`. Notebook 1 removes duplicate rows, processes the data, creates the binary target, encodes categorical columns, and creates the training and testing files used by the modeling notebooks.

The input data includes:

- Age, height, and weight
- Gender and family history
- Food and meal habits
- Water consumption
- Physical activity
- Technology use
- Smoking and calorie-monitoring habits
- Transportation habits

## Feature Experiments

The machine-learning notebook compares four feature sets:

| Feature set | Description |
|---|---|
| Original | Original processed features, including height and weight |
| BMI benchmark | Original features plus calculated BMI |
| Engineered | Original features plus lifestyle ratios |
| Behavioral | Engineered features with BMI-related body measurements removed |

The engineered features are:

- `Activity_screen_ratio`
- `HighCalorie_Activity_Ratio`
- `Water_meal_ratio`

The BMI benchmark is expected to perform extremely well because the obesity labels are closely related to body measurements and BMI. The behavioral experiment is more meaningful for testing whether lifestyle information can predict obesity without relying on height, weight, or BMI.

## Machine-Learning Workflow

### Notebook 1: Data exploration and preprocessing

Notebook 1:

- Loads and explores the raw dataset
- Checks data types and missing values
- Removes exact duplicate rows
- Creates the binary obesity target
- Encodes categorical features
- Creates the processed training and testing files

### Notebook 2: Model training and selection

Notebook 2 is the main machine-learning notebook. It:

- Loads only the processed training data
- Creates one sub-training and validation split
- Builds the original, BMI, engineered, and behavioral feature sets
- Compares Logistic Regression, SVM, and Random Forest
- Uses accuracy, precision, recall, and F1-score
- Performs stratified cross-validation
- Tunes all three model families using `GridSearchCV`
- Compares training error, validation error, and generalization gap
- Creates Logistic Regression coefficient plots
- Saves the selected behavioral Random Forest for later evaluation

The test set is intentionally not used in Notebook 2. It should be used only for final evaluation in Notebook 3.

### Notebook 3: Final evaluation

Notebook 3 is intended for the final test-set evaluation, confusion matrix, final metrics, and error analysis after the model has been selected.

## Current Model-Development Results

For the behavioral feature set, the tuned models produced the following development results:

| Model | Cross-validation F1 | Validation F1 |
|---|---:|---:|
| Logistic Regression | 0.777 | 0.785 |
| SVM | 0.878 | 0.908 |
| Random Forest | 0.908 | 0.933 |

The tuned Random Forest was selected as the strongest behavioral model because it achieved the highest cross-validation and validation F1-scores.

The error analysis also showed a bias-variance difference:

- Logistic Regression has relatively high training and validation error, suggesting high bias.
- Random Forest has nearly zero training error and a larger validation error, suggesting higher variance.
- SVM provides a more balanced bias-variance tradeoff.

## Evaluation Metrics

The project uses more than accuracy because the model must measure both types of classification performance:

- **Accuracy:** Percentage of all correct predictions
- **Precision:** Of the people predicted as obese, how many were actually obese
- **Recall:** Of the people who were actually obese, how many were detected
- **F1-score:** Balance between precision and recall
- **Confusion matrix:** Shows correct and incorrect predictions by class
- **Cross-validation mean and standard deviation:** Measures average performance and stability across folds

F1-score is used as the main model-selection metric because it considers both precision and recall.

## Repository Structure

```text
group8_project/
│
├── data/
│   ├── 11_obesity_risk_levels_train.csv
│   ├── obesity_train.csv
│   └── obesity_test.csv
│
├── notebooks/
│   ├── 01_data_exploration_preprocessing.ipynb
│   ├── 02_model_training_comparison.ipynb
│   ├── 03_model_evaluation_tuning.ipynb
│   └── ml_utils.py
│
├── results/
│   ├── final_behavioral_random_forest.joblib
│   └── model_comparison.csv
│
├── README.md
└── .gitignore
```

## Installation

Create and activate a Python virtual environment, then install the required packages:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter joblib
```

## How to Run the Project

From the project directory, start Jupyter:

```bash
jupyter notebook
```

Run the notebooks in this order:

```text
1. notebooks/01_data_exploration_preprocessing.ipynb
2. notebooks/02_model_training_comparison.ipynb
3. notebooks/03_model_evaluation_tuning.ipynb
```

Notebook 2 imports reusable functions from `notebooks/ml_utils.py`. Keep that file in the `notebooks` directory so the import works correctly.

## Reproducibility and Data-Leakage Controls

The project uses `random_state=42` for reproducible data splits and model results.

Notebook 2:

- Keeps the test set separate from model development
- Uses the same stratified rows for the feature-set comparisons
- Places scaling inside model pipelines
- Uses cross-validation for model selection
- Uses the validation set to compare development results
- Saves the selected model only after model selection

The final test set should not be used to tune hyperparameters or choose between models.

## Limitations

The obesity labels in this dataset are strongly related to height, weight, and BMI. Therefore, models using those variables can achieve very high performance because they can learn a near-direct relationship with the label.

The behavioral experiment removes BMI, height, and weight to provide a more general lifestyle-based analysis. Its performance is lower, but its interpretation is more meaningful for studying lifestyle information.

The model coefficients describe associations learned by the model. They should not be interpreted as proof that a feature causes obesity.

## AI Usage Disclosure

AI tools were used as a learning and coding assistant during this project. AI helped explain machine-learning concepts, suggest improvements to the preprocessing and modeling workflow, reduce repeated code, and improve comments and interpretations.

The team reviewed, modified, and tested the suggested code. The final model choices, feature-engineering decisions, evaluation results, and interpretations were verified by the team. The team is responsible for understanding and explaining the submitted work.

## Team Responsibilities

| Team member | Responsibility |
|---|---|
| Thien Doan | Machine-learning models, feature engineering, cross-validation, tuning, and model interpretation |
| Jonathan Estudillo | Data processing and preprocessing documentation |
| Isa Pudiyapura | Project coordination, report organization, and presentation preparation |
