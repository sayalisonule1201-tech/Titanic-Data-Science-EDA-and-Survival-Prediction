import streamlit as st
import pandas as pd
import numpy as np
import pickle
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    accuracy_score
)

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="Titanic ML Dashboard",
    page_icon="🚢",
    layout="wide"
)

BASE_DIR = Path(r"C:\Users\sachi\OneDrive\Desktop\EDA_DS_Project")

# ==========================================
# CSS
# ==========================================
st.markdown("""
<style>
.stApp {
    background: #F8FAFC;
    color: #343044;
}

[data-testid="stSidebar"] {
    background-color: #D6EAF8;
    border-right: 1px solid #B8D4E8;
}

[data-testid="stSidebar"] * {
    color: #343044;
}

[data-testid="stSidebar"] [data-testid="stAlert"] {
    background: #FFFFFF !important;
    border: 1px solid #DCE5ED;
    border-radius: 12px;
}

[data-testid="stSidebar"] [data-testid="stAlert"] * {
    color: #343044 !important;
}

h1 { color: #51416F !important; }
h2 { color: #52718E !important; }
h3 { color: #52718E !important; }

[data-testid="stMetric"] {
    background: #FFFFFF;
    padding: 18px;
    border: 1px solid #E1E6EF;
    border-radius: 14px;
    box-shadow: 0 2px 8px rgba(50,50,80,0.05);
}

.stButton > button,
.stFormSubmitButton > button {
    background: #DCD6F7;
    color: #343044;
    border: 1px solid #D4DCEB;
    border-radius: 10px;
    font-weight: 600;
}

[data-testid="stDataFrame"] {
    border: 1px solid #E1E6EF;
    border-radius: 10px;
}

hr {
    border-color: #DCD5E9;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD DATA AND MODEL
# ==========================================
@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "Titanic-Dataset.csv")


@st.cache_resource
def load_model():

    with open(BASE_DIR / "titanic_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open(BASE_DIR / "titanic_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    return model, scaler


try:
    df = load_data()
    model, scaler = load_model()

except FileNotFoundError as e:
    st.error(f"File not found: {e}")
    st.stop()


# ==========================================
# PREPARE TEST DATA
# ==========================================
@st.cache_data
def prepare_test_data(data):

    data = data.copy()

    data["Age"] = data["Age"].fillna(
        data["Age"].median()
    )

    data["Embarked"] = data["Embarked"].fillna(
        data["Embarked"].mode()[0]
    )

    X = data[
        ["Pclass", "Sex", "Age", "SibSp",
         "Parch", "Fare", "Embarked"]
    ]

    y = data["Survived"]

    X = pd.get_dummies(
        X,
        columns=["Sex", "Embarked"],
        drop_first=True
    )

    feature_columns = [
        "Pclass", "Age", "SibSp", "Parch",
        "Fare", "Sex_male", "Embarked_Q", "Embarked_S"
    ]

    X = X.reindex(
        columns=feature_columns,
        fill_value=0
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_test, y_test


try:

    X_test, y_test = prepare_test_data(df)

    X_test_scaled = scaler.transform(X_test)

    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    accuracy = accuracy_score(y_test, y_pred)

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True
    )

    fpr, tpr, thresholds = roc_curve(y_test, y_prob)

except Exception as e:

    st.error(f"Model evaluation error: {e}")

    st.info(
        "Check that your saved model, scaler and preprocessing "
        "match the notebook used for training."
    )

    st.stop()


# ==========================================
# MODEL COMPARISON
# ==========================================
model_results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "Accuracy": [80.45, 76.54, 78.21],
    "ROC-AUC": [0.843, 0.797, 0.839]
})


# ==========================================
# SIDEBAR
# ==========================================
st.sidebar.title("🚢 Titanic ML")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "ML Overview",
        "Model Performance",
        "Model Explainability",
        "Survival Prediction",
        "EDA Insights",
        "Dataset Explorer"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Machine Learning Project | Python + Streamlit"
)

st.sidebar.markdown("### Project Information")

st.sidebar.write("**Dataset:** Titanic Dataset")
st.sidebar.write("**Algorithm:** Logistic Regression")
st.sidebar.write("**Task:** Binary Classification")
st.sidebar.write("**Target:** Survival Prediction")

st.sidebar.markdown("---")

st.sidebar.caption(
    "Developed using Python and Machine Learning"
)


# ==========================================
# HELPER FUNCTION
# ==========================================
def heading(title, subtitle):

    st.title(title)
    st.caption(subtitle)
    st.markdown("---")


# ==========================================
# PAGE 1: ML OVERVIEW
# ==========================================
if page == "ML Overview":

    heading(
        "Titanic Survival Prediction",
        "Machine Learning Dashboard | Passenger Survival Classification"
    )

    st.markdown("### Project Overview")

    st.write(
        "This project uses Machine Learning algorithms to predict "
        "whether a Titanic passenger would survive based on passenger "
        "features such as age, gender, passenger class and fare."
    )

    total = len(df)
    survived = int(df["Survived"].sum())
    not_survived = total - survived

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Passengers", f"{total:,}")
    c2.metric("Survived", f"{survived:,}")
    c3.metric("Not Survived", f"{not_survived:,}")
    c4.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

    st.markdown("---")

    st.markdown("### Selected Machine Learning Model")

    left, right = st.columns([1, 1])

    with left:

        st.success("Logistic Regression")

        st.write("**Problem:** Binary Classification")
        st.write("**Training Split:** 80%")
        st.write("**Testing Split:** 20%")
        st.write("**Features:** 8")
        st.write("**Evaluation:** Test Dataset")

    with right:

        st.metric("ROC-AUC Score", f"{auc:.3f}")

        st.metric(
            "Survival Precision",
            f"{report['1']['precision']:.2f}"
        )

        st.metric(
            "Survival Recall",
            f"{report['1']['recall']:.2f}"
        )

    st.markdown("---")

    st.markdown("### Machine Learning Model Comparison")

    fig = px.bar(
        model_results,
        x="Model",
        y="Accuracy",
        color="Model",
        text="Accuracy",
        title="Accuracy Comparison"
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        yaxis_range=[0, 100],
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="white"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.markdown("### Machine Learning Workflow")

    steps = [
        ("01", "Data Collection"),
        ("02", "Data Preprocessing"),
        ("03", "Exploratory Analysis"),
        ("04", "Model Training"),
        ("05", "Model Evaluation"),
        ("06", "Prediction")
    ]

    cols = st.columns(3)

    for i, (number, name) in enumerate(steps):

        with cols[i % 3]:
            st.markdown(f"**{number} | {name}**")


# ==========================================
# PAGE 2: MODEL PERFORMANCE
# ==========================================
elif page == "Model Performance":

    heading(
        "Model Performance Evaluation",
        "Evaluate the trained Logistic Regression model using test data."
    )

    st.markdown("### Performance Metrics")

    precision = report["1"]["precision"]
    recall = report["1"]["recall"]
    f1 = report["1"]["f1-score"]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    c2.metric("Precision", f"{precision:.2f}")
    c3.metric("Recall", f"{recall:.2f}")
    c4.metric("F1-Score", f"{f1:.2f}")

    st.markdown("---")

    st.markdown("### Confusion Matrix")

    fig_cm = px.imshow(
        cm,
        text_auto=True,
        color_continuous_scale="Blues",
        x=["Not Survived", "Survived"],
        y=["Not Survived", "Survived"],
        labels={
            "x": "Predicted Label",
            "y": "Actual Label",
            "color": "Passengers"
        },
        title="Logistic Regression Confusion Matrix"
    )

    st.plotly_chart(
        fig_cm,
        use_container_width=True
    )

    st.markdown("---")

    st.markdown("### ROC Curve")

    fig_roc = go.Figure()

    fig_roc.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"Logistic Regression (AUC = {auc:.3f})",
            line=dict(width=3)
        )
    )

    fig_roc.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Classifier",
            line=dict(dash="dash")
        )
    )

    fig_roc.update_layout(
        title="Receiver Operating Characteristic Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        plot_bgcolor="white",
        paper_bgcolor="white"
    )

    st.plotly_chart(
        fig_roc,
        use_container_width=True
    )

    st.metric("ROC-AUC Score", f"{auc:.3f}")

    st.markdown("---")

    st.markdown("### Classification Report")

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.round(3),
        use_container_width=True
    )

    st.markdown("---")

    st.markdown("### Model Comparison")

    col1, col2 = st.columns(2)

    with col1:

        fig1 = px.bar(
            model_results,
            x="Model",
            y="Accuracy",
            color="Model",
            text="Accuracy",
            title="Accuracy Comparison"
        )

        fig1.update_layout(
            showlegend=False,
            yaxis_range=[0, 100],
            plot_bgcolor="white",
            paper_bgcolor="white"
        )

        st.plotly_chart(
            fig1,
            use_container_width=True
        )

    with col2:

        fig2 = px.bar(
            model_results,
            x="Model",
            y="ROC-AUC",
            color="Model",
            text="ROC-AUC",
            title="ROC-AUC Comparison"
        )

        fig2.update_layout(
            showlegend=False,
            yaxis_range=[0, 1],
            plot_bgcolor="white",
            paper_bgcolor="white"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )


# ==========================================
# PAGE 3: MODEL EXPLAINABILITY
# ==========================================
elif page == "Model Explainability":

    heading(
        "Model Explainability",
        "Understand the influence of input features on model predictions."
    )

    feature_names = [
        "Pclass", "Age", "SibSp", "Parch",
        "Fare", "Sex_male", "Embarked_Q", "Embarked_S"
    ]

    try:

        coefficients = model.coef_[0]

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Coefficient": coefficients,
            "Importance": np.abs(coefficients)
        })

        importance_df = importance_df.sort_values(
            "Importance",
            ascending=True
        )

        st.markdown("### Feature Importance")

        fig = px.bar(
            importance_df,
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            text="Importance",
            title="Absolute Logistic Regression Coefficients"
        )

        fig.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.markdown("---")

        st.markdown("### Coefficient Analysis")

        st.dataframe(
            importance_df.sort_values(
                "Importance",
                ascending=False
            ).round(4),
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "The absolute coefficient represents coefficient magnitude. "
            "Positive and negative signs indicate the direction of the "
            "relationship with the model's prediction."
        )

    except AttributeError:

        st.warning(
            "Model coefficients are not available."
        )


# ==========================================
# PAGE 4: SURVIVAL PREDICTION
# ==========================================
elif page == "Survival Prediction":

    heading(
        "Passenger Survival Prediction",
        "Enter passenger details to generate a Machine Learning prediction."
    )

    st.markdown("### Passenger Details")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            pclass = st.selectbox(
                "Passenger Class",
                [1, 2, 3]
            )

            sex = st.selectbox(
                "Gender",
                ["Female", "Male"]
            )

            age = st.number_input(
                "Age",
                min_value=0.0,
                max_value=100.0,
                value=25.0
            )

            fare = st.number_input(
                "Fare",
                min_value=0.0,
                max_value=600.0,
                value=32.0
            )

        with col2:

            sibsp = st.number_input(
                "Siblings / Spouses Aboard",
                min_value=0,
                max_value=10,
                value=0
            )

            parch = st.number_input(
                "Parents / Children Aboard",
                min_value=0,
                max_value=10,
                value=0
            )

            embarked = st.selectbox(
                "Port of Embarkation",
                ["S", "C", "Q"],
                format_func=lambda x: {
                    "S": "Southampton",
                    "C": "Cherbourg",
                    "Q": "Queenstown"
                }[x]
            )

        submitted = st.form_submit_button(
            "Predict Survival",
            use_container_width=True
        )

    if submitted:

        passenger = pd.DataFrame({
            "Pclass": [pclass],
            "Age": [age],
            "SibSp": [sibsp],
            "Parch": [parch],
            "Fare": [fare],
            "Sex_male": [1 if sex == "Male" else 0],
            "Embarked_Q": [1 if embarked == "Q" else 0],
            "Embarked_S": [1 if embarked == "S" else 0]
        })

        try:

            passenger_scaled = scaler.transform(passenger)

            prediction = model.predict(passenger_scaled)[0]

            probabilities = model.predict_proba(
                passenger_scaled
            )[0]

            survival_probability = probabilities[1] * 100
            death_probability = probabilities[0] * 100

            st.markdown("---")

            st.markdown("### Prediction Result")

            if prediction == 1:

                st.success(
                    "Prediction: Passenger Survived"
                )

            else:

                st.error(
                    "Prediction: Passenger Did Not Survive"
                )

            c1, c2 = st.columns(2)

            c1.metric(
                "Survival Probability",
                f"{survival_probability:.2f}%"
            )

            c2.metric(
                "Not Survived Probability",
                f"{death_probability:.2f}%"
            )

            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=survival_probability,
                    title={"text": "Survival Probability"},
                    number={"suffix": "%"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#52718E"},
                        "steps": [
                            {"range": [0, 50], "color": "#E8EDF4"},
                            {"range": [50, 100], "color": "#D6EAF8"}
                        ]
                    }
                )
            )

            fig.update_layout(
                height=300,
                paper_bgcolor="rgba(0,0,0,0)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        except Exception as e:

            st.error(f"Prediction error: {e}")


# ==========================================
# PAGE 5: EDA INSIGHTS - DYNAMIC FILTERS
# ==========================================
elif page == "EDA Insights":

    heading(
        "Exploratory Data Analysis",
        "Explore passenger patterns using interactive filters."
    )

    st.markdown("### Filter Passenger Data")

    filter_col1, filter_col2, filter_col3, filter_col4 = st.columns(4)

    # Passenger Class Filter
    with filter_col1:

        selected_class_eda = st.multiselect(
            "Passenger Class",
            options=sorted(df["Pclass"].dropna().unique().tolist()),
            default=sorted(df["Pclass"].dropna().unique().tolist()),
            key="eda_class_filter"
        )

    # Gender Filter
    with filter_col2:

        gender_options = sorted(
            df["Sex"].dropna().unique().tolist()
        )

        selected_gender_eda = st.multiselect(
            "Gender",
            options=gender_options,
            default=gender_options,
            key="eda_gender_filter"
        )

    # Embarked Filter
    with filter_col3:

        embarked_options = (
            sorted(df["Embarked"].dropna().unique().tolist())
            + ["Unknown"]
        )

        selected_embarked_eda = st.multiselect(
            "Embarked",
            options=embarked_options,
            default=embarked_options,
            key="eda_embarked_filter"
        )

    # Age Filter
    with filter_col4:

        age_min = int(df["Age"].min())
        age_max = int(df["Age"].max())

        selected_age_range = st.slider(
            "Age Range",
            min_value=age_min,
            max_value=age_max,
            value=(age_min, age_max),
            key="eda_age_filter"
        )

    # ======================================
    # APPLY FILTERS
    # ======================================
    embarked_filter_values = df["Embarked"].fillna("Unknown")

    age_filter = (
        df["Age"].isna()
        | df["Age"].between(
            selected_age_range[0],
            selected_age_range[1]
        )
    )

    eda_df = df[
        df["Pclass"].isin(selected_class_eda)
        & df["Sex"].isin(selected_gender_eda)
        & embarked_filter_values.isin(selected_embarked_eda)
        & age_filter
    ].copy()

    st.markdown("---")

    if eda_df.empty:

        st.warning(
            "No passengers match the selected filters. "
            "Please change your filters."
        )

    else:

        eda_survived = int(
            (eda_df["Survived"] == 1).sum()
        )

        eda_not_survived = int(
            (eda_df["Survived"] == 0).sum()
        )

        eda_survival_rate = (
            eda_df["Survived"].mean() * 100
        )

        # ==================================
        # FILTERED DATASET SUMMARY
        # ==================================
        st.markdown("### Filtered Dataset Summary")

        metric1, metric2, metric3, metric4 = st.columns(4)

        metric1.metric(
            "Passengers",
            f"{len(eda_df):,}"
        )

        metric2.metric(
            "Survived",
            f"{eda_survived:,}"
        )

        metric3.metric(
            "Not Survived",
            f"{eda_not_survived:,}"
        )

        metric4.metric(
            "Survival Rate",
            f"{eda_survival_rate:.2f}%"
        )

        st.markdown("---")

        # ==================================
        # SURVIVAL DISTRIBUTION
        # ==================================
        col1, col2 = st.columns(2)

        with col1:

            fig1 = px.pie(
                names=["Survived", "Not Survived"],
                values=[
                    eda_survived,
                    eda_not_survived
                ],
                hole=0.5,
                title="Survival Distribution"
            )

            fig1.update_layout(
                plot_bgcolor="white",
                paper_bgcolor="white"
            )

            st.plotly_chart(
                fig1,
                use_container_width=True
            )

        # ==================================
        # SURVIVAL BY GENDER
        # ==================================
        with col2:

            gender_df = (
                eda_df.groupby("Sex")["Survived"]
                .mean()
                .reset_index()
            )

            gender_df["Survival Rate"] = (
                gender_df["Survived"] * 100
            )

            fig2 = px.bar(
                gender_df,
                x="Sex",
                y="Survival Rate",
                color="Sex",
                text="Survival Rate",
                title="Survival Rate by Gender"
            )

            fig2.update_traces(
                texttemplate="%{text:.1f}%",
                textposition="outside"
            )

            fig2.update_layout(
                yaxis_range=[0, 100],
                showlegend=False,
                plot_bgcolor="white",
                paper_bgcolor="white"
            )

            st.plotly_chart(
                fig2,
                use_container_width=True
            )

        st.markdown("---")

        col3, col4 = st.columns(2)

        # ==================================
        # SURVIVAL BY PASSENGER CLASS
        # ==================================
        with col3:

            class_df = (
                eda_df.groupby("Pclass")["Survived"]
                .mean()
                .reset_index()
            )

            class_df["Survival Rate"] = (
                class_df["Survived"] * 100
            )

            fig3 = px.bar(
                class_df,
                x="Pclass",
                y="Survival Rate",
                color="Pclass",
                text="Survival Rate",
                title="Survival Rate by Passenger Class"
            )

            fig3.update_traces(
                texttemplate="%{text:.1f}%",
                textposition="outside"
            )

            fig3.update_layout(
                yaxis_range=[0, 100],
                showlegend=False,
                plot_bgcolor="white",
                paper_bgcolor="white"
            )

            st.plotly_chart(
                fig3,
                use_container_width=True
            )

        # ==================================
        # AGE DISTRIBUTION
        # ==================================
        with col4:

            fig4 = px.histogram(
                eda_df,
                x="Age",
                color="Survived",
                nbins=30,
                title="Age Distribution by Survival",
                labels={
                    "Survived": "Survival Status"
                }
            )

            fig4.update_layout(
                plot_bgcolor="white",
                paper_bgcolor="white"
            )

            st.plotly_chart(
                fig4,
                use_container_width=True
            )

        st.markdown("---")

        # ==================================
        # FARE DISTRIBUTION
        # ==================================
        st.markdown("### Fare Distribution")

        fig5 = px.box(
            eda_df,
            x="Pclass",
            y="Fare",
            color="Pclass",
            title="Fare by Passenger Class"
        )

        fig5.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white"
        )

        st.plotly_chart(
            fig5,
            use_container_width=True
        )

        # ==================================
        # CORRELATION HEATMAP
        # ==================================
        st.markdown("### Correlation Heatmap")

        numeric_df = eda_df.select_dtypes(
            include=np.number
        )

        if len(numeric_df) > 1 and numeric_df.shape[1] > 1:

            fig6 = px.imshow(
                numeric_df.corr(),
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                aspect="auto",
                title="Feature Correlation"
            )

            fig6.update_layout(
                plot_bgcolor="white",
                paper_bgcolor="white"
            )

            st.plotly_chart(
                fig6,
                use_container_width=True
            )

        else:

            st.info(
                "Not enough filtered records to calculate correlations."
            )

        st.caption(
            f"Showing {len(eda_df):,} of {len(df):,} "
            "passengers based on the selected filters."
        )


# ==========================================
# PAGE 6: DATASET EXPLORER
# ==========================================
elif page == "Dataset Explorer":

    heading(
        "Dataset Explorer",
        "Inspect, filter and explore Titanic passenger records."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Records",
        f"{len(df):,}"
    )

    c2.metric(
        "Total Features",
        len(df.columns)
    )

    c3.metric(
        "Missing Values",
        f"{df.isnull().sum().sum():,}"
    )

    st.markdown("---")

    st.markdown("### Dataset Filters")

    col1, col2 = st.columns(2)

    with col1:

        selected_class = st.multiselect(
            "Passenger Class",
            sorted(df["Pclass"].dropna().unique()),
            default=sorted(df["Pclass"].dropna().unique())
        )

    with col2:

        selected_gender = st.multiselect(
            "Gender",
            sorted(df["Sex"].dropna().unique()),
            default=sorted(df["Sex"].dropna().unique())
        )

    filtered_df = df[
        df["Pclass"].isin(selected_class)
        & df["Sex"].isin(selected_gender)
    ]

    st.write(
        f"Records Found: **{len(filtered_df)}**"
    )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Filtered Dataset",
        filtered_df.to_csv(index=False).encode("utf-8"),
        "titanic_filtered_dataset.csv",
        "text/csv"
    )

    st.markdown("---")

    st.markdown("### Missing Values Analysis")

    missing_df = df.isnull().sum().reset_index()

    missing_df.columns = [
        "Feature",
        "Missing Values"
    ]

    missing_df = missing_df[
        missing_df["Missing Values"] > 0
    ]

    if not missing_df.empty:

        fig = px.bar(
            missing_df,
            x="Feature",
            y="Missing Values",
            color="Feature",
            text="Missing Values",
            title="Missing Values by Feature"
        )

        fig.update_layout(
            showlegend=False,
            plot_bgcolor="white",
            paper_bgcolor="white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.success(
            "No missing values found."
        )


# ==========================================
# FOOTER
# ==========================================
st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#777; padding:10px;">
        Titanic Survival Prediction | Machine Learning Project
        <br>
        Python | Scikit-learn | Streamlit | Plotly
    </div>
    """,
    unsafe_allow_html=True
)