import streamlit as st
import pandas as pd
import numpy as np
from sklearn import preprocessing
from sklearn.ensemble import RandomForestClassifier
import csv

# ------------------ Load Data ------------------
training = pd.read_csv('Data/Training.csv')
training.columns = training.columns.str.replace(r"\.\d+$", "", regex=True)
training = training.loc[:, ~training.columns.duplicated()]

cols = training.columns[:-1]
x = training[cols]
y = training['prognosis']

le = preprocessing.LabelEncoder()
y = le.fit_transform(y)

model = RandomForestClassifier(n_estimators=300, random_state=42)
model.fit(x, y)

symptoms_dict = {symptom: idx for idx, symptom in enumerate(x)}

# Load Description
description_list = {}
with open('MasterData/symptom_Description.csv') as csv_file:
    for row in csv.reader(csv_file):
        description_list[row[0]] = row[1]

# Load Precautions
precautionDictionary = {}
with open('MasterData/symptom_precaution.csv') as csv_file:
    for row in csv.reader(csv_file):
        precautionDictionary[row[0]] = [row[1], row[2], row[3], row[4]]

# ------------------ Prediction ------------------
def predict_disease(symptoms_list):
    input_vector = np.zeros(len(symptoms_dict))

    for symptom in symptoms_list:
        if symptom in symptoms_dict:
            input_vector[symptoms_dict[symptom]] = 1

    pred_proba = model.predict_proba([input_vector])[0]
    pred_class = np.argmax(pred_proba)
    disease = le.inverse_transform([pred_class])[0]
    confidence = round(pred_proba[pred_class] * 100, 2)
    return disease, confidence

# ------------------ GUI ------------------
st.title("🩺 Healthcare Disease Prediction Chatbot")
st.write("Enter your symptoms and the system will predict your possible disease.")

user_symptoms = st.multiselect(
    "Select your symptoms:",
    symptoms_dict.keys()
)

if st.button("Predict"):
    if len(user_symptoms) == 0:
        st.error("Please select at least one symptom.")
    else:
        disease, confidence = predict_disease(user_symptoms)

        st.success(f"### Predicted Disease: **{disease}**")
        st.info(f"### Confidence: **{confidence}%**")

        st.write("### 📝 About the disease:")
        st.write(description_list.get(disease, "No description available."))

        st.write("### 🛡 Precautions:")
        for p in precautionDictionary[disease]:
            st.write(f"- {p}")
