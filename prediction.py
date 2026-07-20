import joblib
import pandas as pd

# Load the saved model
model = joblib.load("model.pkl")

print("=== Diabetes Prediction ===")

pregnancies = int(input("Pregnancies: "))
glucose = float(input("Glucose: "))
blood_pressure = float(input("Blood Pressure: "))
skin_thickness = float(input("Skin Thickness: "))
insulin = float(input("Insulin: "))
bmi = float(input("BMI: "))
dpf = float(input("Diabetes Pedigree Function: "))
age = int(input("Age: "))

patient = pd.DataFrame([[pregnancies, glucose, blood_pressure,
                         skin_thickness, insulin,
                         bmi, dpf, age]],
                       columns=[
                           "Pregnancies",
                           "Glucose",
                           "BloodPressure",
                           "SkinThickness",
                           "Insulin",
                           "BMI",
                           "DiabetesPedigreeFunction",
                           "Age"
                       ])

prediction = model.predict(patient)

if prediction[0] == 1:
    print("\nPrediction: The patient is likely to have Diabetes.")
else:
    print("\nPrediction: The patient is not likely to have Diabetes.")