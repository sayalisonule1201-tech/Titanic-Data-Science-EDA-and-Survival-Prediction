# 🚢 Titanic Data Science – EDA & Survival Prediction

A complete Data Science and Machine Learning project based on the Titanic passenger dataset. This project includes Exploratory Data Analysis (EDA), data preprocessing, interactive visualizations, Machine Learning model training, model evaluation, and passenger survival prediction using Python and Streamlit.

## 🚀 Live Demo

Try the deployed application here:

🔗 **[Titanic Data Science – EDA & Survival Prediction](https://titanic-data-science-eda-and-survival-prediction-d8appbmhazcry.streamlit.app/)**

Explore interactive EDA visualizations, model performance, and passenger survival predictions through the live Streamlit application.

## Intern ID

**CIS1349**

## 📌 Project Overview

The Titanic dataset contains passenger information such as age, gender, passenger class, fare, family members, and embarkation point.

The main objective of this project is to analyze passenger data, discover meaningful patterns, and build Machine Learning models to predict whether a passenger survived the Titanic disaster.

The project combines Data Analysis, Data Visualization, Machine Learning, and Web App Deployment in one interactive application.

## 🎯 Project Objectives

- Perform Exploratory Data Analysis (EDA) on the Titanic dataset.
- Understand survival patterns and relationships between passenger features.
- Clean and preprocess the dataset.
- Build and compare multiple Machine Learning models.
- Evaluate model performance using classification metrics.
- Predict passenger survival using a trained model.
- Develop and deploy an interactive Streamlit web application.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Plotly, Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Web Framework:** Streamlit
- **Model Storage:** Pickle
- **Development Environment:** VS Code / Jupyter Notebook
- **Deployment:** Streamlit Community Cloud
- **Version Control:** GitHub

## 📊 Exploratory Data Analysis (EDA)

EDA is performed to understand the dataset and identify important patterns.

### EDA Visualizations

- Survival Distribution
- Survival Rate by Gender
- Survival Rate by Passenger Class
- Age Distribution by Survival
- Fare Distribution
- Correlation Heatmap

### Interactive EDA Filters

Users can explore the dataset using filters such as:

- Passenger Class
- Gender
- Embarked
- Age Range

These filters help users analyze different passenger groups and understand survival patterns.

## 🤖 Machine Learning Models

Three Machine Learning classification algorithms are used and compared:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

### Features Used for Prediction

- Passenger Class (Pclass)
- Gender (Sex)
- Age
- Number of Siblings/Spouses (SibSp)
- Number of Parents/Children (Parch)
- Fare
- Embarkation Point (Embarked)

### Data Preprocessing

- Handling missing values
- Encoding categorical variables
- Feature selection
- Feature scaling using StandardScaler
- Train-test splitting

## 📈 Model Performance

The models are evaluated using accuracy and ROC-AUC score.

| Machine Learning Model | Accuracy | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 80.45% | 0.843 |
| Decision Tree | 76.54% | 0.797 |
| Random Forest | 78.21% | 0.839 |

**Evaluation Metrics:**

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC Curve
- ROC-AUC Score
- Classification Report

*Note: Results may vary depending on data preprocessing and train-test splitting.*

## 🌐 Streamlit Application Features

The application contains six interactive sections:

### 1. ML Overview
- Project overview
- Dataset information
- Machine Learning summary

### 2. Model Performance
- Model comparison
- Confusion Matrix
- ROC Curve
- Classification Report

### 3. Model Explainability
- Logistic Regression coefficient-based feature importance
- Understanding the influence of input features

### 4. Survival Prediction
- Enter passenger details
- Predict survival outcome
- View survival probability

### 5. EDA Insights
- Interactive data visualizations
- Dynamic filters
- Survival pattern analysis

### 6. Dataset Explorer
- Explore passenger records
- Apply dataset filters
- Download filtered data as CSV

## 📂 Project Structure

```text
Titanic-Data-Science-EDA-and-Survival-Prediction/
│
├── app.py
├── Titanic-Dataset.csv
├── titanic_model.pkl
├── titanic_scaler.pkl
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/sayalisonule1201-tech/Titanic-Data-Science-EDA-and-Survival-Prediction.git
```

### Step 2: Open the Project Folder

```bash
cd Titanic-Data-Science-EDA-and-Survival-Prediction
```

### Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📦 Requirements

The project uses the following Python libraries:

```text
streamlit
pandas
numpy
plotly
scikit-learn
matplotlib
seaborn
```

## 📌 Dataset Information

- **Dataset:** Titanic Dataset
- **Total Records:** 891
- **Total Columns:** 12
- **Target Variable:** Survived

The target variable represents:

- `0` – Did Not Survive
- `1` – Survived

## 🔄 Project Workflow

1. Dataset Collection
2. Data Understanding
3. Data Cleaning and Preprocessing
4. Exploratory Data Analysis (EDA)
5. Data Visualization
6. Feature Selection and Scaling
7. Machine Learning Model Training
8. Model Evaluation and Comparison
9. Survival Prediction
10. Streamlit App Development
11. Deployment using Streamlit Community Cloud

## 🎓 Learning Outcomes

Through this project, I gained practical experience in:

- Python programming for Data Science
- Data Cleaning and Preprocessing
- Exploratory Data Analysis
- Data Visualization
- Machine Learning Classification
- Model Evaluation
- Interactive Dashboard Development
- Streamlit Application Deployment
- GitHub Repository Management

## 🔮 Future Improvements

- Experiment with additional Machine Learning algorithms.
- Improve model performance through hyperparameter tuning.
- Add more interactive visualizations.
- Improve prediction explainability.
- Enhance the application UI and user experience.

## 👩‍💻 Author

**Sayali Sonule**

GitHub: [sayalisonule1201-tech](https://github.com/sayalisonule1201-tech)

## ⭐ Conclusion

This project demonstrates an end-to-end Data Science workflow, starting from data analysis and preprocessing to Machine Learning model development and deployment.

It provides an interactive platform to explore Titanic passenger data, understand survival patterns, evaluate classification models, and predict passenger survival.

---

⭐ If you find this project interesting, feel free to explore the repository and try the live demo!
