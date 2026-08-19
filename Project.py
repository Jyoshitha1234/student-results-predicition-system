import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ======================================================
# DATASET GENERATION
# ======================================================

np.random.seed(42)

n = 500

hours_study = np.random.randint(1, 13, n)
attendance = np.random.randint(40, 101, n)
previous_marks = np.random.randint(30, 101, n)
assignments_done = np.random.randint(0, 11, n)
sleep_hours = np.random.randint(4, 11, n)

score = (
    hours_study * 4
    + attendance * 0.30
    + previous_marks * 0.50
    + assignments_done * 2
    + sleep_hours * 1.50
)

result = (score >= 80).astype(int)

df = pd.DataFrame({
    "Hours_Study": hours_study,
    "Attendance": attendance,
    "Previous_Marks": previous_marks,
    "Assignments_Done": assignments_done,
    "Sleep_Hours": sleep_hours,
    "Result": result
})

df.to_csv("student_data.csv", index=False)

print("Dataset Created Successfully")
print(df.head())

# ======================================================
# MACHINE LEARNING
# ======================================================

X = df.drop("Result", axis=1)
y = df["Result"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)

model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========\n")

print(f"Accuracy  : {accuracy*100:.2f}%")
print(f"Precision : {precision*100:.2f}%")
print(f"Recall    : {recall*100:.2f}%")
print(f"F1 Score  : {f1*100:.2f}%")

print("\nConfusion Matrix\n")
print(cm)

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("\nFiles Saved Successfully")
print("student_data.csv")
print("model.pkl")
print("scaler.pkl")