
import streamlit as st
import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Production Disruption System",
    page_icon="🏭",
    layout="wide"
)

st.title("🏭 AI-Based Production Disruption Prediction System")
st.caption("Predictive maintenance using the UCI AI4I 2020 dataset")


# ==========================================
# 2. DATASET CONFIGURATION
# ==========================================

DATA_FILE = "ai4i2020.csv"

FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type"
]

NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

TARGET = "Machine failure"

REQUIRED_COLUMNS = FEATURES + [TARGET]


# ==========================================
# 3. DATA VALIDATION
# ==========================================

def validate_dataset(data):

    data.columns = data.columns.str.strip()

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        return False, missing_columns

    return True, []


def prepare_dataset(data):

    data = data.copy()
    data.columns = data.columns.str.strip()

    valid, missing = validate_dataset(data)

    if not valid:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing)
        )

    for column in NUMERIC_FEATURES + [TARGET]:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    data["Type"] = data["Type"].replace("", np.nan)

    data = data.dropna(subset=[TARGET])

    data = data[data[TARGET].isin([0, 1])]

    if data.empty:
        raise ValueError("No valid records found in the dataset.")

    if data[TARGET].nunique() < 2:
        raise ValueError(
            "The dataset must contain both normal and failure records."
        )

    return data


# ==========================================
# 4. LOAD DATASET
# ==========================================

@st.cache_data
def load_dataset():

    return pd.read_csv(DATA_FILE)


if not os.path.exists(DATA_FILE):

    st.error(
        "Dataset file not found. Place ai4i2020.csv "
        "in the same folder as app.py."
    )

    st.stop()


try:

    raw_data = load_dataset()
    data = prepare_dataset(raw_data)

except Exception as error:

    st.error(f"Dataset loading error: {error}")
    st.stop()


# ==========================================
# 5. TRAIN MACHINE LEARNING MODEL
# ==========================================

@st.cache_resource
def train_model(dataset):

    X = dataset[FEATURES]
    y = dataset[TARGET].astype(int)

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
            ("categorical", categorical_transformer, ["Type"])
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1
                )
            )
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    matrix = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    classifier = model.named_steps["classifier"]
    transformed_names = (
        model.named_steps["preprocessor"].get_feature_names_out()
    )

    importance = pd.DataFrame({
        "Feature": transformed_names,
        "Importance": classifier.feature_importances_
    }).sort_values(
        by="Importance", ascending=False
    )

    metrics = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }

    return model, metrics, matrix, importance


try:

    model, metrics, confusion, importance = train_model(data)

except Exception as error:

    st.error(f"Model training error: {error}")
    st.stop()


# ==========================================
# 6. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🏭 Navigation")

page = st.sidebar.radio(
    "Select a Page",
    [
        "Dashboard",
        "Machine Health",
        "AI Prediction",
        "Agent Recommendations",
        "Feedback",
        "Dataset Upload"
    ]
)

st.sidebar.divider()

st.sidebar.success("AI Model Ready")
st.sidebar.write(f"Total Records: {len(data):,}")


# ==========================================
# 7. DASHBOARD
# ==========================================

if page == "Dashboard":

    st.header("📊 Production Dashboard")

    total_records = len(data)

    failure_count = int(data[TARGET].sum())
    normal_count = total_records - failure_count

    failure_percentage = (
        failure_count / total_records * 100
        if total_records else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{total_records:,}")
    col2.metric("Normal Records", f"{normal_count:,}")
    col3.metric("Machine Failures", f"{failure_count:,}")
    col4.metric("Failure Rate", f"{failure_percentage:.2f}%")

    st.divider()

    st.subheader("Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{metrics['Accuracy']:.2%}")
    col2.metric("Precision", f"{metrics['Precision']:.2%}")
    col3.metric("Recall", f"{metrics['Recall']:.2%}")
    col4.metric("F1 Score", f"{metrics['F1 Score']:.2%}")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Machine Failure Distribution")

        failure_chart = pd.DataFrame({
            "Category": ["Normal", "Failure"],
            "Records": [normal_count, failure_count]
        })

        st.bar_chart(
            failure_chart.set_index("Category")
        )

    with col2:

        st.subheader("Feature Importance")

        st.bar_chart(
            importance.head(10).set_index("Feature")
        )

    st.divider()

    st.subheader("Sensor Data Distribution")

    def make_histogram(series, bins=15):

        counts = pd.cut(
            series.dropna(),
            bins=bins
        ).value_counts(sort=False)

        result = counts.rename_axis(
            "Range"
        ).reset_index(name="Count")

        result["Range"] = result["Range"].astype(str)

        return result.set_index("Range")

    col1, col2 = st.columns(2)

    with col1:

        st.write("Air Temperature Distribution")

        st.bar_chart(
            make_histogram(data["Air temperature [K]"])
        )

    with col2:

        st.write("Process Temperature Distribution")

        st.bar_chart(
            make_histogram(data["Process temperature [K]"])
        )

    col1, col2 = st.columns(2)

    with col1:

        st.write("Rotational Speed Distribution")

        st.bar_chart(
            make_histogram(data["Rotational speed [rpm]"])
        )

    with col2:

        st.write("Tool Wear Distribution")

        st.bar_chart(
            make_histogram(data["Tool wear [min]"])
        )

    st.divider()

    st.subheader("Confusion Matrix")

    confusion_df = pd.DataFrame(
        confusion,
        index=["Actual Normal", "Actual Failure"],
        columns=["Predicted Normal", "Predicted Failure"]
    )

    st.dataframe(confusion_df, use_container_width=True)


# ==========================================
# 8. MACHINE HEALTH
# ==========================================

elif page == "Machine Health":

    st.header("⚙️ Machine Health Monitoring")

    st.write("Select a record from the dataset.")

    selected_index = st.selectbox(
        "Select Record",
        data.index.tolist()
    )

    selected = data.loc[selected_index]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Air Temperature",
        f"{selected['Air temperature [K]']:.2f} K"
    )

    col2.metric(
        "Process Temperature",
        f"{selected['Process temperature [K]']:.2f} K"
    )

    col3.metric(
        "Rotational Speed",
        f"{selected['Rotational speed [rpm]']:.0f} rpm"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Torque",
        f"{selected['Torque [Nm]']:.2f} Nm"
    )

    col2.metric(
        "Tool Wear",
        f"{selected['Tool wear [min]']:.0f} min"
    )

    col3.metric(
        "Machine Type",
        str(selected["Type"])
    )

    st.divider()

    st.subheader("Selected Machine Readings")

    readings = pd.DataFrame({
        "Parameter": FEATURES,
        "Value": [
            selected[column] for column in FEATURES
        ]
    })

    st.dataframe(
        readings,
        use_container_width=True,
        hide_index=True
    )

    if int(selected[TARGET]) == 1:

        st.error("Machine failure is recorded for this dataset entry.")

    else:

        st.success("No machine failure is recorded for this dataset entry.")


# ==========================================
# 9. AI PREDICTION
# ==========================================

elif page == "AI Prediction":

    st.header("🤖 AI Machine Failure Prediction")

    st.write(
        "Enter machine readings to estimate the probability "
        "of a machine failure."
    )

    col1, col2 = st.columns(2)

    with col1:

        air_temperature = st.number_input(
            "Air Temperature (K)",
            min_value=290.0,
            max_value=310.0,
            value=300.0,
            step=0.1
        )

        process_temperature = st.number_input(
            "Process Temperature (K)",
            min_value=290.0,
            max_value=320.0,
            value=310.0,
            step=0.1
        )

        rotational_speed = st.number_input(
            "Rotational Speed (rpm)",
            min_value=500,
            max_value=5000,
            value=1500
        )

    with col2:

        torque = st.number_input(
            "Torque (Nm)",
            min_value=0.0,
            max_value=100.0,
            value=40.0,
            step=0.1
        )

        tool_wear = st.number_input(
            "Tool Wear (min)",
            min_value=0,
            max_value=300,
            value=100
        )

        machine_type = st.selectbox(
            "Machine Type",
            ["L", "M", "H"]
        )

    if st.button("Predict Machine Failure", type="primary"):

        input_data = pd.DataFrame([{
            "Air temperature [K]": air_temperature,
            "Process temperature [K]": process_temperature,
            "Rotational speed [rpm]": rotational_speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear,
            "Type": machine_type
        }])

        prediction = int(model.predict(input_data)[0])

        probabilities = model.predict_proba(input_data)[0]

        failure_class_index = list(
            model.classes_
        ).index(1)

        failure_probability = probabilities[
            failure_class_index
        ]

        st.divider()

        st.subheader("Prediction Result")

        st.metric(
            "Estimated Failure Probability",
            f"{failure_probability:.2%}"
        )

        st.progress(float(failure_probability))

        if prediction == 1:

            st.error("⚠️ AI Prediction: Machine Failure")

        else:

            st.success("✅ AI Prediction: No Machine Failure")

        st.caption(
            "This is a model estimate based on the training dataset, "
            "not a guarantee of actual machine behavior."
        )


# ==========================================
# 10. AGENT RECOMMENDATIONS
# ==========================================

elif page == "Agent Recommendations":

    st.header("🧠 Agent Recommendations")

    st.write(
        "Recommendations based on machine readings and "
        "the AI model's estimated failure probability."
    )

    selected_index = st.selectbox(
        "Select Machine Record",
        data.index.tolist(),
        key="recommendation_record"
    )

    selected = data.loc[selected_index]

    input_data = pd.DataFrame([{
        column: selected[column] for column in FEATURES
    }])

    probabilities = model.predict_proba(input_data)[0]

    failure_class_index = list(
        model.classes_
    ).index(1)

    probability = probabilities[failure_class_index]

    st.metric(
        "Estimated Failure Probability",
        f"{probability:.2%}"
    )

    st.divider()

    if probability >= 0.50:

        st.error("HIGH RISK")

        st.write("Recommended actions:")

        st.write("- Inspect the machine immediately.")
        st.write("- Check temperature and torque readings.")
        st.write("- Schedule preventive maintenance.")
        st.write("- Review machine operating conditions.")

    elif probability >= 0.20:

        st.warning("MEDIUM RISK")

        st.write("Recommended actions:")

        st.write("- Monitor machine readings regularly.")
        st.write("- Check tool wear.")
        st.write("- Schedule a maintenance inspection.")

    else:

        st.success("LOW RISK")

        st.write("Recommended actions:")

        st.write("- Continue normal machine operation.")
        st.write("- Maintain regular inspections.")
        st.write("- Record machine readings periodically.")

    st.caption(
        "Risk categories are illustrative demo thresholds, "
        "not official industrial safety limits."
    )


# ==========================================
# 11. FEEDBACK
# ==========================================

elif page == "Feedback":

    st.header("📝 User Feedback")

    st.write("Share your feedback about the prediction system.")

    name = st.text_input("Enter Your Name")

    feedback_type = st.selectbox(
        "Feedback Category",
        [
            "Prediction Accuracy",
            "User Interface",
            "Machine Monitoring",
            "Suggestions",
            "Other"
        ]
    )

    rating = st.slider(
        "Rate the Application",
        min_value=1,
        max_value=5,
        value=3
    )

    comments = st.text_area("Enter Your Feedback")

    if st.button("Submit Feedback"):

        if not comments.strip():

            st.warning("Please enter your feedback.")

        else:

            feedback_data = pd.DataFrame([{
                "Name": name,
                "Category": feedback_type,
                "Rating": rating,
                "Comments": comments
            }])

            feedback_file = "feedback.csv"

            feedback_data.to_csv(
                feedback_file,
                mode="a",
                header=not os.path.exists(feedback_file),
                index=False
            )

            st.success("Feedback submitted successfully!")


# ==========================================
# 12. DATASET UPLOAD
# ==========================================

elif page == "Dataset Upload":

    st.header("📂 Dataset Upload")

    st.write(
        "Upload another AI4I-compatible CSV dataset. "
        "It must contain all six input columns and the target column."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            uploaded_data = pd.read_csv(uploaded_file)

            uploaded_data.columns = (
                uploaded_data.columns.str.strip()
            )

            valid, missing_columns = validate_dataset(
                uploaded_data
            )

            if not valid:

                st.error(
                    "Missing required columns: "
                    + ", ".join(missing_columns)
                )

            else:

                st.success("All required AI4I columns are present.")

                cleaned_upload = prepare_dataset(uploaded_data)

                st.subheader("Uploaded Dataset Preview")

                st.dataframe(
                    uploaded_data.head(10),
                    use_container_width=True
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Records",
                    f"{len(cleaned_upload):,}"
                )

                col2.metric(
                    "Machine Failures",
                    int(cleaned_upload[TARGET].sum())
                )

                col3.metric(
                    "Normal Records",
                    int(
                        len(cleaned_upload)
                        - cleaned_upload[TARGET].sum()
                    )
                )

                st.divider()

                if st.button("Train Model on Uploaded Dataset"):

                    try:

                        with st.spinner("Training model..."):

                            upload_model, upload_metrics, upload_cm, upload_importance = train_model(
                                cleaned_upload
                            )

                        st.success(
                            "Model trained successfully on the uploaded dataset."
                        )

                        col1, col2, col3, col4 = st.columns(4)

                        col1.metric(
                            "Accuracy",
                            f"{upload_metrics['Accuracy']:.2%}"
                        )

                        col2.metric(
                            "Precision",
                            f"{upload_metrics['Precision']:.2%}"
                        )

                        col3.metric(
                            "Recall",
                            f"{upload_metrics['Recall']:.2%}"
                        )

                        col4.metric(
                            "F1 Score",
                            f"{upload_metrics['F1 Score']:.2%}"
                        )

                        st.subheader("Uploaded Dataset Feature Importance")

                        st.bar_chart(
                            upload_importance.head(10).set_index("Feature")
                        )

                    except Exception as error:

                        st.error(f"Training error: {error}")

        except Exception as error:

            st.error(f"Unable to read uploaded CSV: {error}")


# ==========================================
# 13. FOOTER
# ==========================================

st.sidebar.divider()

st.sidebar.caption(
    "AI-Based Production Disruption Prediction System"
)

st.sidebar.caption(
    "Built using Python, Streamlit and Machine Learning"
)
