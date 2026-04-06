# Diabetes_Prediction_ML

This project implements a machine learning model to predict the onset of diabetes based on diagnostic measurements. The model is built using a Support Vector Machine (SVM) classifier. The dataset used is the PIMA Indian Diabetes Dataset.
## Dependencies

*   `numpy`
*   `pandas`
*   `sklearn` (Scikit-learn) for preprocessing, model selection, SVM, and metrics

  ## Data Collection and Analysis

The dataset, `diabetes.csv`, contains various health indicators and an 'Outcome' variable indicating diabetes status (0 for non-diabetic, 1 for diabetic).

### Dataset Overview:
*   **Shape**: The dataset contains 768 rows and 9 columns.
*   **Statistical Measures**: Basic descriptive statistics provide insights into the distribution of each feature.
*   **Outcome Distribution**: The dataset includes 500 non-diabetic and 268 diabetic cases.
*   **Grouped Means**: A comparison of feature means between diabetic and non-diabetic groups shows differences in indicators like Glucose, BMI, and Age.

## Data Standardization

All features (excluding the 'Outcome' label) are standardized using `StandardScaler` to bring them to a common scale. This is a crucial preprocessing step for many machine learning algorithms, including SVM, to ensure that no single feature dominates the learning process due to its scale.

## Train-Test Split

The standardized data is split into training and testing sets. A 80-20 split is used, with 80% of the data allocated for training and 20% for testing. `stratify=Y` is used to ensure that both the training and testing sets have a similar proportion of diabetic and non-diabetic cases as the original dataset. `random_state=2` ensures reproducibility.

## Model Training

A Support Vector Machine (SVM) classifier with a `linear` kernel is used for training the model. The classifier is trained on the `X_train` and `Y_train` datasets.

## Model Evaluation

The model's performance is evaluated using accuracy scores on both the training and test datasets.

*   **Training Data Accuracy**: 0.7866
*   **Test Data Accuracy**: 0.7727

These scores indicate that the model performs reasonably well and does not show significant signs of overfitting, as the training and test accuracies are close.

## Making a Prediction System

The trained model can be used to predict the diabetes status for new input data. The process involves:

1.  **Input Data**: Provide a tuple of new diagnostic measurements.
2.  **Numpy Array Conversion**: Convert the input data into a NumPy array.
3.  **Reshaping**: Reshape the array to match the input format expected by the model (1 instance with multiple features).
4.  **Standardization**: Standardize the new input data using the *same scaler* that was fitted on the training data.
5.  **Prediction**: Use the trained SVM classifier to predict the outcome.
6.  **Output**: The system will print whether the person is diabetic or not based on the prediction.
