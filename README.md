# Wine Quality Prediction ML Project

A complete beginner-friendly machine learning project that predicts the quality of red wine using chemical properties such as acidity, sugar, pH, sulphates, and alcohol content.

## Dataset

The project uses the **Wine Quality dataset** from the UCI Machine Learning Repository.

Dataset source:
https://archive.ics.uci.edu/dataset/186/wine+quality

The application automatically downloads the red wine dataset on first run.

## Project Features

- Downloads the dataset automatically
- Performs preprocessing and validation
- Trains a Random Forest Regression model
- Evaluates the model using MAE, RMSE, and R²
- Saves the trained model
- Generates feature-importance and prediction charts
- Provides an interactive Streamlit web application
- Includes a Windows one-click launcher

## Folder Structure

```text
wine_quality_ml_project/
│
├── app.py
├── train.py
├── data_loader.py
├── requirements.txt
├── run_windows.bat
├── README.md
├── data/
├── models/
└── outputs/
```

## Installation

Open Command Prompt in this folder and run:

```bash
pip install -r requirements.txt
```

## Train the Model

```bash
python train.py
```

## Run the Web App

```bash
streamlit run app.py
```

On Windows, you can also double-click:

```text
run_windows.bat
```

## Input Features

- Fixed acidity
- Volatile acidity
- Citric acid
- Residual sugar
- Chlorides
- Free sulfur dioxide
- Total sulfur dioxide
- Density
- pH
- Sulphates
- Alcohol

## Output

The model predicts wine quality on the original dataset scale, usually between 3 and 8.

## Note

This project is intended for educational use.
