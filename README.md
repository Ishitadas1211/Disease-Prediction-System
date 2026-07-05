# Disease Prediction from Medical Data

## Overview
This project predicts the possibility of heart disease using machine learning classification algorithms. It analyzes patient medical data such as age, blood pressure, cholesterol level, chest pain type, and other clinical features to determine whether a patient is likely to have heart disease.

## Objective
To build a machine learning model that predicts heart disease based on structured medical data and compares the performance of multiple classification algorithms.

## Dataset
- UCI Heart Disease Dataset
- File: `heart.csv`

## Algorithms Used
- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest Classifier

## Libraries Used
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- joblib

## Project Structure

```
Disease-Prediction-System/
│
├── dataset/
│   └── heart.csv
│
├── models/
│   ├── disease_model.pkl
│   └── scaler.pkl
│
├── results/
│   ├── accuracy_graph.png
│   ├── confusion_matrix.png
│   └── feature_importance.png
│
├── Disease_Prediction.py
├── README.md
├── requirements.txt
└── .gitignore
```

## Workflow
1. Load the heart disease dataset.
2. Handle missing values.
3. Convert data into numeric format.
4. Split the dataset into training and testing sets.
5. Scale the feature values.
6. Train three machine learning models.
7. Compare model accuracies.
8. Generate a confusion matrix.
9. Generate feature importance and accuracy comparison graphs.
10. Save the best-performing model.

## Output
The project generates:
- Accuracy Comparison Graph
- Confusion Matrix
- Feature Importance Graph
- Trained Machine Learning Model (`disease_model.pkl`)
- Scaler (`scaler.pkl`)

## Results
The model compares the performance of:
- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest Classifier

The best-performing model is automatically selected and saved for future predictions.

## Future Improvements
- Interactive user input for disease prediction
- Web application using Flask or Streamlit
- Support for multiple disease datasets
- Hyperparameter tuning for improved accuracy

## Author
Ishita Das