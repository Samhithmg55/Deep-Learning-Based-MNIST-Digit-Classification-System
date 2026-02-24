import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from utils import (
    load_data,
    preprocess_data,
    split_data,
    evaluate_model,
    print_dataset_info
)


MODEL_PATH_LR = "linear_model.pkl"
MODEL_PATH_RF = "random_forest_model.pkl"


def train_models(X_train, y_train):
    print("\nTraining Linear Regression...")
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)

    print("Training Random Forest Regressor...")
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)

    return lr_model, rf_model


def save_models(lr_model, rf_model):
    joblib.dump(lr_model, MODEL_PATH_LR)
    joblib.dump(rf_model, MODEL_PATH_RF)
    print("\nModels saved successfully.")


def load_models():
    lr_model = joblib.load(MODEL_PATH_LR)
    rf_model = joblib.load(MODEL_PATH_RF)
    print("\nModels loaded successfully.")
    return lr_model, rf_model


def predict_student_score(model, scaler):
    print("\nEnter student details for prediction:")
    hours = float(input("Hours studied per day: "))
    attendance = float(input("Attendance percentage: "))
    prev_score = float(input("Previous exam score: "))

    input_df = pd.DataFrame([[hours, attendance, prev_score]],
                            columns=["hours_studied", "attendance", "previous_score"])

    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)

    print(f"\nPredicted Final Score: {prediction[0]:.2f}")


def main():
    print("=== Student Performance Prediction System ===")

    # Load dataset
    df = load_data("data.csv")
    print_dataset_info(df)

    # Preprocess
    X, y, scaler = preprocess_data(df, target_column="final_score")

    # Split
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Train models
    lr_model, rf_model = train_models(X_train, y_train)

    # Evaluate models
    lr_mae, lr_r2 = evaluate_model(lr_model, X_test, y_test)
    rf_mae, rf_r2 = evaluate_model(rf_model, X_test, y_test)

    print("\n=== Model Evaluation ===")
    print(f"Linear Regression -> MAE: {lr_mae:.2f}, R2 Score: {lr_r2:.2f}")
    print(f"Random Forest     -> MAE: {rf_mae:.2f}, R2 Score: {rf_r2:.2f}")

    # Choose best model
    if rf_r2 > lr_r2:
        best_model = rf_model
        print("\nRandom Forest selected as best model.")
    else:
        best_model = lr_model
        print("\nLinear Regression selected as best model.")

    # Save models
    save_models(lr_model, rf_model)

    # Prediction loop
    while True:
        choice = input("\nDo you want to predict a student's score? (y/n): ").lower()
        if choice == "y":
            predict_student_score(best_model, scaler)
        else:
            print("Exiting...")
            break


if __name__ == "__main__":
    main()