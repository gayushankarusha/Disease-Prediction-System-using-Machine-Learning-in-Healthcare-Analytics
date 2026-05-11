
# ============================
# IMPORTS
# ============================
import streamlit as st
import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE

# ============================
# STEP 1: LOAD & PREPARE DATA
# ============================
df = pd.read_csv("C:\\Users\\USER\Desktop\disease prediction system\disease_prediction_dataset.csv")

df['Gender'] = df['Gender'].map({'Male':0, 'Female':1})
df = pd.get_dummies(df, columns=['Symptoms'])
le = LabelEncoder()
df['Medical_History'] = le.fit_transform(df['Medical_History'].astype(str))
df[['BP_Systolic','BP_Diastolic']] = df['Blood_Pressure'].str.split('/', expand=True).astype(int)
df.drop(columns=['Blood_Pressure','Patient_ID'], inplace=True, errors='ignore')

df['Symptom_Count'] = df[[c for c in df.columns if c.startswith('Symptoms_')]].sum(axis=1)
df['BP_Risk'] = (df['BP_Systolic'] + df['BP_Diastolic']) / 2
df['Metabolic_Risk'] = df['Cholesterol'] * df['Sugar_Level']

# ============================
# STEP 2: TRAIN MODELS
# ============================
X = df.drop(columns=['Disease'])
y = df['Disease']

label_y = LabelEncoder()
y_encoded = label_y.fit_transform(y)

X = X.apply(pd.to_numeric, errors='coerce').fillna(0)
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, solver='saga'),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(n_estimators=100),
    "Naive Bayes": GaussianNB(),
    "Support Vector Machine": SVC(probability=True)
}

trained_models = {}
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_balanced)

for name, model in models.items():
    if name in ["Logistic Regression", "Support Vector Machine"]:
        model.fit(X_train_scaled, y_train_balanced)
    else:
        model.fit(X_train_balanced, y_train_balanced)
    trained_models[name] = model

# ============================
# STEP 3: PREDICTION FUNCTION
# ============================
def predict_one_disease(new_patient_dict, trained_models, X_train, scaler=None):
    new_patient_dict['Symptom_Count'] = sum([new_patient_dict[c] for c in new_patient_dict if c.startswith('Symptoms_')])
    new_patient_dict['BP_Risk'] = (new_patient_dict['BP_Systolic'] + new_patient_dict['BP_Diastolic']) / 2
    new_patient_dict['Metabolic_Risk'] = new_patient_dict['Cholesterol'] * new_patient_dict['Sugar_Level']

    new_patient_df = pd.DataFrame([new_patient_dict])
    new_patient_df = new_patient_df.reindex(columns=X_train.columns, fill_value=0)

    predictions = []
    for name, model in trained_models.items():
        if name in ["Logistic Regression", "Support Vector Machine"] and scaler is not None:
            pred = model.predict(scaler.transform(new_patient_df))[0]
        else:
            pred = model.predict(new_patient_df)[0]
        predictions.append(pred)

    final_prediction_encoded = Counter(predictions).most_common(1)[0][0]
    return label_y.inverse_transform([final_prediction_encoded])[0]

# ============================
# STEP 4: STREAMLIT DASHBOARD
# ============================
st.title("🩺 Disease Prediction Dashboard")
st.sidebar.header("Enter Patient Details")

age = st.sidebar.number_input("Age", 1, 120, 40)
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
bp_sys = st.sidebar.number_input("BP Systolic", 80, 250, 120)
bp_dia = st.sidebar.number_input("BP Diastolic", 50, 150, 80)
sugar = st.sidebar.number_input("Sugar Level", 1, 50, 5)
chol = st.sidebar.number_input("Cholesterol", 100, 400, 200)
history = st.sidebar.number_input("Medical History (encoded)", 0, 10, 0)

symptoms = {
    'Symptoms_Cough': st.sidebar.checkbox("Cough"),
    'Symptoms_Chest Pain': st.sidebar.checkbox("Chest Pain"),
    'Symptoms_Fatigue': st.sidebar.checkbox("Fatigue"),
    'Symptoms_Headache': st.sidebar.checkbox("Headache"),
    'Symptoms_Short Breath': st.sidebar.checkbox("Short Breath"),
    'Symptoms_Fever': st.sidebar.checkbox("Fever"),
    'Symptoms_Dizziness': st.sidebar.checkbox("Dizziness")
}

new_patient = {
    'Age': age,
    'Gender': 0 if gender == "Male" else 1,
    'BP_Systolic': bp_sys,
    'BP_Diastolic': bp_dia,
    'Sugar_Level': sugar,
    'Cholesterol': chol,
    'Medical_History': history,
    **symptoms
}

if st.sidebar.button("Predict Disease"):
    final_disease = predict_one_disease(new_patient, trained_models, X_train, scaler)
    st.success(f"Final Predicted Disease: {final_disease}")
