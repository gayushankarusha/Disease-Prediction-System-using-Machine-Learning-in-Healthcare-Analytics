import pandas as pd

# Load dataset from CSV
df = pd.read_csv("C:\\Users\\USER\Desktop\disease prediction system\disease_prediction_dataset.csv")

# Display first 5 rows
print(df.head())

#step_2_I
# Fill numeric columns with mean
df.fillna(df.mean(numeric_only=True), inplace=True)

# Fill categorical columns with mode safely
for col in df.select_dtypes(include=['object','string']).columns:
    if not df[col].mode().empty:
        df[col] = df[col].fillna(df[col].mode()[0])
    
#step_2_II

# Encode Gender
df['Gender'] = df['Gender'].map({'Male':0, 'Female':1})

# One-hot encode Symptoms
df = pd.get_dummies(df, columns=['Symptoms'])

#step_2_III
# normalizing numerical values
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()
df['Sugar_Level'] = encoder.fit_transform(df['Sugar_Level'])

num_features = ['Age','Cholesterol','Sugar_Level']
df[num_features] = scaler.fit_transform(df[num_features])

#STEP_3

import seaborn as sns
import matplotlib.pyplot as plt

# Countplot of Symptoms vs Disease
sns.countplot(x='Disease', hue='Symptoms_Chest Pain', data=df)
plt.title("Chest Pain vs Disease")
plt.xticks(rotation=45)
plt.show()

symptom_cols = [col for col in df.columns if col.startswith('Symptoms_')]
df_melted = df.melt(id_vars=['Disease'], value_vars=symptom_cols,
                    var_name='Symptom', value_name='Present')

sns.countplot(x='Disease', hue='Symptom', data=df_melted[df_melted['Present']==1])
plt.title("Symptoms vs Disease")
plt.xticks(rotation=45)
plt.show()

# Boxplot of Age vs Disease
sns.boxplot(x='Disease', y='Age', data=df)
plt.title("Age vs Disease")
plt.xticks(rotation=45)
plt.show()

# Heatmap of correlations
sns.heatmap(df[['Age','Cholesterol','Sugar_Level']].corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

#step 4:
# Count how many symptoms each patient has
symptom_cols = [col for col in df.columns if col.startswith('Symptoms_')]
df['Symptom_Count'] = df[symptom_cols].sum(axis=1)

# Split Blood Pressure into systolic/diastolic
df[['BP_Systolic','BP_Diastolic']] = df['Blood_Pressure'].str.split('/', expand=True).astype(int)

# Create combined risk features
df['BP_Risk'] = (df['BP_Systolic'] + df['BP_Diastolic']) / 2
df['Metabolic_Risk'] = df['Cholesterol'] * df['Sugar_Level']
df.drop(columns=['Patient_ID'], inplace=True)

from sklearn.preprocessing import LabelEncoder

# Encode Medical_History into numeric labels
le = LabelEncoder()
df['Medical_History'] = le.fit_transform(df['Medical_History'].astype(str))


#STEP_5
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

# --- Step 1: Fix Blood Pressure ---
# Split into systolic/diastolic numeric columns
df[['BP_Systolic','BP_Diastolic']] = df['Blood_Pressure'].str.split('/', expand=True).astype(float)

# Drop original string column safely
df = df.drop(columns=['Blood_Pressure'], errors='ignore')

# --- Step 2: Define Features and Target ---
y = df['Disease']                     # target
X = df.drop(columns=['Disease'], errors='ignore')  # features

# --- Step 3: Train-Test Split ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Step 4: Initialize Models ---
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(n_estimators=100),
    "Naive Bayes": GaussianNB(),
    "Support Vector Machine": SVC()
}

# --- Step 5: Train and Evaluate ---
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results[name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Report": classification_report(y_test, y_pred, zero_division=0)
    }
    print(f"\n{name}")
    print("Accuracy:", results[name]["Accuracy"])
    print("Classification Report:\n", results[name]["Report"])

#STEP_6

from sklearn.preprocessing import StandardScaler

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, solver='saga'),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(n_estimators=100),
    "Naive Bayes": GaussianNB(),
    "Support Vector Machine": SVC()
}

results = {}
for name, model in models.items():
    # Use scaled data for LR and SVM
    if name in ["Logistic Regression", "Support Vector Machine"]:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    
    results[name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Report": classification_report(y_test, y_pred, zero_division=0)
    }
    print(f"\n{name}")
    print("Accuracy:", results[name]["Accuracy"])
    print("Classification Report:\n", results[name]["Report"])

#STEP_8
from sklearn.model_selection import train_test_split

# Features and target
X = df.drop(columns=['Disease'], errors='ignore')
y = df['Disease']

# Split dataset (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

# --- Step 1: Train/Test Split ---
X = df.drop(columns=['Disease'])
y = df['Disease']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Step 2: Balance Dataset with SMOTE ---
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

# --- Step 3: Initialize Models ---
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, solver='saga'),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(n_estimators=100),
    "Naive Bayes": GaussianNB(),
    "Support Vector Machine": SVC(probability=True)
}

# --- Step 4: Train Models ---
trained_models = {}
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_balanced)
X_test_scaled = scaler.transform(X_test)

for name, model in models.items():
    if name in ["Logistic Regression", "Support Vector Machine"]:
        model.fit(X_train_scaled, y_train_balanced)
    else:
        model.fit(X_train_balanced, y_train_balanced)
    trained_models[name] = model
    print(f"{name} trained successfully.")

# --- Step 5: Prediction Function ---
def predict_all_models(new_patient_dict, trained_models, X_train):
    # Normalize symptoms to binary (0/1)
    for key in new_patient_dict:
        if key.startswith("Symptoms_") and new_patient_dict[key] > 1:
            new_patient_dict[key] = 1

    # Add engineered features
    new_patient_dict['Symptom_Count'] = sum([new_patient_dict[c] for c in new_patient_dict if c.startswith('Symptoms_')])
    new_patient_dict['BP_Risk'] = (new_patient_dict['BP_Systolic'] + new_patient_dict['BP_Diastolic']) / 2
    new_patient_dict['Metabolic_Risk'] = new_patient_dict['Cholesterol'] * new_patient_dict['Sugar_Level']

    new_patient_df = pd.DataFrame([new_patient_dict])
    new_patient_df = new_patient_df.reindex(columns=X_train.columns, fill_value=0)

    results = {}
    for name, model in trained_models.items():
        if name in ["Logistic Regression", "Support Vector Machine"]:
            results[name] = model.predict(scaler.transform(new_patient_df))[0]
        else:
            results[name] = model.predict(new_patient_df)[0]
    return results

# --- Step 6: Example New Patient ---
new_patient = {
    'Age': 60,
    'Gender': 0,
    'BP_Systolic': 145,
    'BP_Diastolic': 90,
    'Sugar_Level': 7,
    'Cholesterol': 250,
    'Medical_History': 2,
    'Symptoms_Cough': 0,
    'Symptoms_Chest Pain': 1,
    'Symptoms_Fatigue': 1,
    'Symptoms_Headache': 0,
    'Symptoms_Short Breath': 1,
    'Symptoms_Fever': 0,
    'Symptoms_Dizziness': 0
}

predictions = predict_all_models(new_patient, trained_models, X_train)
print("Predictions across models:", predictions)

#STEP_9
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# Example: Evaluate Random Forest
model = trained_models["Random Forest"]
y_pred = model.predict(X_test)

# --- Metrics ---
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average='weighted', zero_division=0))
print("Recall:", recall_score(y_test, y_pred, average='weighted', zero_division=0))
print("F1-Score:", f1_score(y_test, y_pred, average='weighted', zero_division=0))
print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))

# --- Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=model.classes_,
            yticklabels=model.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Random Forest")
plt.show()






import pandas as pd
from collections import Counter

def predict_one_disease(new_patient_dict, trained_models, X_train, scaler=None):
    # Normalize symptoms to binary (0/1)
    for key in new_patient_dict:
        if key.startswith("Symptoms_") and new_patient_dict[key] > 1:
            new_patient_dict[key] = 1

    # Add engineered features
    new_patient_dict['Symptom_Count'] = sum([new_patient_dict[c] for c in new_patient_dict if c.startswith('Symptoms_')])
    new_patient_dict['BP_Risk'] = (new_patient_dict['BP_Systolic'] + new_patient_dict['BP_Diastolic']) / 2
    new_patient_dict['Metabolic_Risk'] = new_patient_dict['Cholesterol'] * new_patient_dict['Sugar_Level']

    new_patient_df = pd.DataFrame([new_patient_dict])
    new_patient_df = new_patient_df.reindex(columns=X_train.columns, fill_value=0)

    # Collect predictions from all models
    predictions = []
    for name, model in trained_models.items():
        if name in ["Logistic Regression", "Support Vector Machine"] and scaler is not None:
            pred = model.predict(scaler.transform(new_patient_df))[0]
        else:
            pred = model.predict(new_patient_df)[0]
        predictions.append(pred)

    # Majority vote (consensus)
    final_prediction = Counter(predictions).most_common(1)[0][0]
    return final_prediction

# --- Example usage ---
new_patient = {
    'Age': 60,
    'Gender': 0,
    'BP_Systolic': 145,
    'BP_Diastolic': 90,
    'Sugar_Level': 7,
    'Cholesterol': 250,
    'Medical_History': 2,
    'Symptoms_Cough': 0,
    'Symptoms_Chest Pain': 1,
    'Symptoms_Fatigue': 1,
    'Symptoms_Headache': 0,
    'Symptoms_Short Breath': 1,
    'Symptoms_Fever': 0,
    'Symptoms_Dizziness': 0
}

final_disease = predict_one_disease(new_patient, trained_models, X_train, scaler)
print("Final Predicted Disease (Consensus):", final_disease)


# --- Another patient ---
new_patient2 = {
    'Age': 35,
    'Gender': 1,  # 0 = Female, 1 = Male
    'BP_Systolic': 118,
    'BP_Diastolic': 76,
    'Sugar_Level': 4,
    'Cholesterol': 170,
    'Medical_History': 1,
    'Symptoms_Cough': 1,
    'Symptoms_Chest Pain': 0,
    'Symptoms_Fatigue': 0,
    'Symptoms_Headache': 1,
    'Symptoms_Short Breath': 0,
    'Symptoms_Fever': 1,
    'Symptoms_Dizziness': 0
}

# --- Predict consensus disease ---
final_disease2 = predict_one_disease(new_patient2, trained_models, X_train, scaler)
print("Final Predicted Disease (Consensus):", final_disease2)

def predict_all_models(new_patient_dict, trained_models, X_train, scaler=None):
    # Normalize symptoms to binary (0/1)
    for key in new_patient_dict:
        if key.startswith("Symptoms_") and new_patient_dict[key] > 1:
            new_patient_dict[key] = 1

    # Add engineered features
    new_patient_dict['Symptom_Count'] = sum([new_patient_dict[c] for c in new_patient_dict if c.startswith('Symptoms_')])
    new_patient_dict['BP_Risk'] = (new_patient_dict['BP_Systolic'] + new_patient_dict['BP_Diastolic']) / 2
    new_patient_dict['Metabolic_Risk'] = new_patient_dict['Cholesterol'] * new_patient_dict['Sugar_Level']

    new_patient_df = pd.DataFrame([new_patient_dict])
    new_patient_df = new_patient_df.reindex(columns=X_train.columns, fill_value=0)

    results = {}
    for name, model in trained_models.items():
        if name in ["Logistic Regression", "Support Vector Machine"] and scaler is not None:
            results[name] = model.predict(scaler.transform(new_patient_df))[0]
        else:
            results[name] = model.predict(new_patient_df)[0]
    return results

# --- Example Patients ---
patients = [
    {'Patient_ID': 1, 'Age': 85, 'Gender': 1, 'BP_Systolic': 200, 'BP_Diastolic': 82,
     'Sugar_Level': 32, 'Cholesterol': 190, 'Medical_History': 5,
     'Symptoms_Cough': 1, 'Symptoms_Chest Pain': 1, 'Symptoms_Fatigue': 1,
     'Symptoms_Headache': 0, 'Symptoms_Short Breath': 1, 'Symptoms_Fever': 1, 'Symptoms_Dizziness': 1},
    {'Patient_ID': 2, 'Age': 35, 'Gender': 0, 'BP_Systolic': 118, 'BP_Diastolic': 76,
     'Sugar_Level': 4, 'Cholesterol': 170, 'Medical_History': 1,
     'Symptoms_Cough': 1, 'Symptoms_Chest Pain': 0, 'Symptoms_Fatigue': 0,
     'Symptoms_Headache': 1, 'Symptoms_Short Breath': 0, 'Symptoms_Fever': 1, 'Symptoms_Dizziness': 0}
]

for patient in patients:
    predictions = predict_all_models(patient, trained_models, X_train, scaler)
    print(f"Patient {patient['Patient_ID']} predictions:", predictions)


import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# --- Run Predictions for Multiple Patients ---
patients = [
    {
        'Patient_ID': 1,
        'Age': 85, 'Gender': 1, 'BP_Systolic': 200, 'BP_Diastolic': 82,
        'Sugar_Level': 32, 'Cholesterol': 190, 'Medical_History': 5,
        'Symptoms_Cough': 1, 'Symptoms_Chest Pain': 1, 'Symptoms_Fatigue': 1,
        'Symptoms_Headache': 0, 'Symptoms_Short Breath': 1, 'Symptoms_Fever': 1, 'Symptoms_Dizziness': 1
    },
    {
        'Patient_ID': 2,
        'Age': 35, 'Gender': 0, 'BP_Systolic': 118, 'BP_Diastolic': 76,
        'Sugar_Level': 4, 'Cholesterol': 170, 'Medical_History': 1,
        'Symptoms_Cough': 1, 'Symptoms_Chest Pain': 0, 'Symptoms_Fatigue': 0,
        'Symptoms_Headache': 1, 'Symptoms_Short Breath': 0, 'Symptoms_Fever': 1, 'Symptoms_Dizziness': 0
    }
]

for patient in patients:
    final_disease = predict_one_disease(patient, trained_models, X_train, scaler)
    print(f"Patient {patient['Patient_ID']} -> Final Predicted Disease: {final_disease}")

# --- Evaluate Models to Find Best ---
model_scores = {}
for name, model in trained_models.items():
    if name in ["Logistic Regression", "Support Vector Machine"] and scaler is not None:
        y_pred = model.predict(scaler.transform(X_test))
    else:
        y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    model_scores[name] = {"Accuracy": acc, "Precision": prec, "Recall": rec, "F1-Score": f1}

# --- Print Scores ---
print("\nModel Performance:")
for model, scores in model_scores.items():
    print(f"{model}: Accuracy={scores['Accuracy']:.2f}, Precision={scores['Precision']:.2f}, "
          f"Recall={scores['Recall']:.2f}, F1-Score={scores['F1-Score']:.2f}")

# --- Find Best Model by F1-Score ---
best_model = max(model_scores, key=lambda k: model_scores[k]["F1-Score"])
print("\nBest Model for this Project:", best_model)

# --- Optional: Visualize Performance ---
scores_df = pd.DataFrame(model_scores).T
scores_df.plot(kind='bar', figsize=(10,6))
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.xticks(rotation=45)
plt.legend(loc="lower right")
plt.show()
