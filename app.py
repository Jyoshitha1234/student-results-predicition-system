import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ======================================
# PAGE CONFIG
# ======================================

st.set_page_config(
    page_title="Student Result Prediction System",
    page_icon="🎓",
    layout="wide"
)

# ======================================
# LOAD FILES
# ======================================

model = pickle.load(open("model.pkl","rb"))
scaler = pickle.load(open("scaler.pkl","rb"))
df = pd.read_csv("student_data.csv")

# ======================================
# TITLE
# ======================================

st.title("🎓 Student Result Prediction System")
st.markdown("---")

st.write(
"""
This application predicts whether a student will **PASS**
or **FAIL** using Machine Learning.
"""
)

# ======================================
# TABS
# ======================================

tab1, tab2, tab3 = st.tabs([
    "Prediction",
    "Data Analysis",
    "Model Performance"
])

# ======================================
# TAB 1
# ======================================

with tab1:

    st.header("Enter Student Details")

    c1,c2 = st.columns(2)

    with c1:

        hours = st.slider(
            "Study Hours",
            1,
            12,
            6
        )

        attendance = st.slider(
            "Attendance (%)",
            40,
            100,
            75
        )

        previous_marks = st.slider(
            "Previous Marks",
            30,
            100,
            60
        )

    with c2:

        assignments = st.slider(
            "Assignments Completed",
            0,
            10,
            5
        )

        sleep = st.slider(
            "Sleep Hours",
            4,
            10,
            7
        )

    if st.button("Predict Result"):

        input_data = np.array([[
            hours,
            attendance,
            previous_marks,
            assignments,
            sleep
        ]])

        scaled = scaler.transform(input_data)

        prediction = model.predict(scaled)[0]

        probability = model.predict_proba(scaled)[0]

        if prediction == 1:

            st.success("✅ PASS")

            st.metric(
                "Confidence",
                f"{probability[1]*100:.2f}%"
            )

        else:

            st.error("❌ FAIL")

            st.metric(
                "Confidence",
                f"{probability[0]*100:.2f}%"
            )

        st.subheader("Student Details")

        summary = pd.DataFrame({

            "Feature":[
                "Study Hours",
                "Attendance",
                "Previous Marks",
                "Assignments",
                "Sleep Hours"
            ],

            "Value":[
                hours,
                attendance,
                previous_marks,
                assignments,
                sleep
            ]

        })

        st.table(summary)

# ======================================
# TAB 2 : DATA ANALYSIS
# ======================================

with tab2:

    st.header("📊 Student Data Analysis")

    total_students = len(df)
    pass_students = len(df[df["Result"] == 1])
    fail_students = len(df[df["Result"] == 0])

    pass_rate = (pass_students / total_students) * 100

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Students", total_students)
    c2.metric("Passed", pass_students)
    c3.metric("Failed", fail_students)
    c4.metric("Pass Rate", f"{pass_rate:.2f}%")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Study Hours vs Previous Marks")

        fig, ax = plt.subplots(figsize=(6,4))

        ax.scatter(
            df["Hours_Study"],
            df["Previous_Marks"],
            color="blue"
        )

        ax.set_xlabel("Study Hours")
        ax.set_ylabel("Previous Marks")

        st.pyplot(fig)

    with col2:

        st.subheader("Attendance vs Previous Marks")

        fig, ax = plt.subplots(figsize=(6,4))

        ax.scatter(
            df["Attendance"],
            df["Previous_Marks"],
            color="green"
        )

        ax.set_xlabel("Attendance")
        ax.set_ylabel("Previous Marks")

        st.pyplot(fig)

    st.markdown("---")

    col3, col4 = st.columns(2)

    with col3:

        st.subheader("Pass / Fail Distribution")

        fig, ax = plt.subplots(figsize=(5,5))

        ax.pie(
            [pass_students, fail_students],
            labels=["PASS","FAIL"],
            autopct="%1.1f%%",
            startangle=90,
            colors=["green","red"]
        )

        st.pyplot(fig)

    with col4:

        st.subheader("Previous Marks Distribution")

        fig, ax = plt.subplots(figsize=(6,4))

        ax.hist(
            df["Previous_Marks"],
            bins=10,
            color="orange",
            edgecolor="black"
        )

        ax.set_xlabel("Marks")
        ax.set_ylabel("Frequency")

        st.pyplot(fig)

    st.markdown("---")

    st.subheader("Dataset Preview")

    st.dataframe(df.head(20))

    st.subheader("Dataset Statistics")

    st.dataframe(df.describe())

# ======================================
# TAB 3 : MODEL PERFORMANCE
# ======================================

with tab3:

    st.header("📈 Model Performance")

    # Features & Target
    X = df[[
        "Hours_Study",
        "Attendance",
        "Previous_Marks",
        "Assignments_Done",
        "Sleep_Hours"
    ]]

    y = df["Result"]

    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    X_test_scaled = scaler.transform(X_test)

    y_pred = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Accuracy", f"{accuracy*100:.2f}%")
    c2.metric("Precision", f"{precision*100:.2f}%")
    c3.metric("Recall", f"{recall*100:.2f}%")
    c4.metric("F1 Score", f"{f1*100:.2f}%")

    st.markdown("---")

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6,5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["FAIL","PASS"],
        yticklabels=["FAIL","PASS"],
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    st.pyplot(fig)

    st.markdown("---")

    st.subheader("Feature Importance")

    importance = pd.DataFrame({

        "Feature":[
            "Hours Study",
            "Attendance",
            "Previous Marks",
            "Assignments",
            "Sleep Hours"
        ],

        "Importance":abs(model.coef_[0])

    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    fig, ax = plt.subplots(figsize=(7,4))

    ax.bar(
        importance["Feature"],
        importance["Importance"],
        color="purple"
    )

    plt.xticks(rotation=20)

    st.pyplot(fig)

    st.markdown("---")

    st.success("🎉 Student Result Prediction System Completed Successfully")

st.markdown("---")
st.caption("Developed using Python • Streamlit • Scikit-Learn • Pandas • NumPy • Matplotlib • Seaborn")