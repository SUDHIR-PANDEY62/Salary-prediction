import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

@st.cache_data
def load_data(path="employ_salary.csv"):
    df = pd.read_csv(path)
    df = df.drop(["EmployeeID", "Name"], axis=1, errors="ignore")
    return df

@st.cache_data
def encode_categorical_columns(dataframe, categorical_cols):
    df = dataframe.copy()
    encoders = {}
    for col in categorical_cols:
        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col].astype(str))
        encoders[col] = encoder
    return df, encoders

@st.cache_resource
def train_model(data, categorical_cols):
    encoded_data, encoders = encode_categorical_columns(data, categorical_cols)
    X = encoded_data.drop("Monthly_Salary", axis=1)
    y = encoded_data["Monthly_Salary"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "mae": mean_absolute_error(y_test, y_pred),
        "r2": r2_score(y_test, y_pred),
    }

    return model, encoders, metrics

st.set_page_config(page_title="Salary Prediction", layout="centered")
st.title("Salary Prediction App")

st.markdown(
    "This app trains a salary prediction model on the uploaded dataset and predicts "
    "monthly salary based on user inputs."
)

DATA_PATH = "employ_salary.csv"

try:
    data = load_data(DATA_PATH)
except FileNotFoundError:
    st.error(f"Dataset not found: {DATA_PATH}. Make sure the CSV is in the project root.")
    st.stop()

categorical_cols = ["Department", "Education_Level", "Gender", "City"]
model, encoders, metrics = train_model(data, categorical_cols)

with st.expander("Dataset preview"):
    st.dataframe(data.head())

with st.expander("Model metrics"):
    st.write(f"Training rows: {metrics['train_rows']}")
    st.write(f"Testing rows: {metrics['test_rows']}")
    st.write(f"Mean Absolute Error: {metrics['mae']:.2f}")
    st.write(f"R2 Score: {metrics['r2']:.2f}")

st.subheader("Enter employee details")

col1, col2 = st.columns(2)

with col1:
    department = st.selectbox("Department", encoders["Department"].classes_)
    experience = st.number_input("Experience (years)", min_value=0.0, max_value=50.0, value=1.0, step=0.5)
    education = st.selectbox("Education Level", encoders["Education_Level"].classes_)

with col2:
    age = st.number_input("Age", min_value=18, max_value=90, value=25)
    gender = st.selectbox("Gender", encoders["Gender"].classes_)
    city = st.selectbox("City", encoders["City"].classes_)

if st.button("Predict Salary"):
    input_df = pd.DataFrame(
        [
            {
                "Department": encoders["Department"].transform([department])[0],
                "Experience_Years": experience,
                "Education_Level": encoders["Education_Level"].transform([education])[0],
                "Age": age,
                "Gender": encoders["Gender"].transform([gender])[0],
                "City": encoders["City"].transform([city])[0],
            }
        ]
    )

    prediction = model.predict(input_df)[0]
    st.success(f"Predicted Monthly Salary: ₹{prediction:,.2f}")
    st.write("This prediction is based on a simple linear regression model trained on the dataset.")
