import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def encode_categorical_columns(dataframe, categorical_cols):
    encoders = {}
    for col in categorical_cols:
        encoder = LabelEncoder()
        dataframe[col] = encoder.fit_transform(dataframe[col])
        encoders[col] = encoder
    return dataframe, encoders


def get_encoded_value(encoders, column_name, user_value):
    encoder = encoders[column_name]
    cleaned_value = user_value.strip()

    if cleaned_value not in encoder.classes_:
        valid_values = ", ".join(encoder.classes_)
        raise ValueError(f"{column_name} must be one of: {valid_values}")

    return encoder.transform([cleaned_value])[0]


data = pd.read_csv("employ_salary.csv")
data = data.drop(["EmployeeID", "Name"], axis=1)

categorical_cols = ["Department", "Education_Level", "Gender", "City"]
data, le_dict = encode_categorical_columns(data, categorical_cols)

X = data.drop("Monthly_Salary", axis=1)
y = data["Monthly_Salary"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel trained successfully.")
print(f"Training rows: {len(X_train)}")
print(f"Testing rows: {len(X_test)}")
print(f"Mean Absolute Error: {mae:.2f}")
print(f"R2 Score: {r2:.2f}\n")

print("Available options from your uploaded dataset:")
for column in categorical_cols:
    print(f"{column}: {', '.join(le_dict[column].classes_)}")

experience = float(input("\nEnter Experience_Years: "))
education = input("Enter Education Level: ")
age = int(input("Enter Age: "))
gender = input("Enter Gender: ")
department = input("Enter Department: ")
city = input("Enter City: ")

input_data = pd.DataFrame(
    [[
        get_encoded_value(le_dict, "Department", department),
        experience,
        get_encoded_value(le_dict, "Education_Level", education),
        age,
        get_encoded_value(le_dict, "Gender", gender),
        get_encoded_value(le_dict, "City", city),
    ]],
    columns=['Department', 'Experience_Years', 'Education_Level', 'Age', 'Gender', 'City'],
)

prediction = model.predict(input_data)
print(f"\nPredicted Monthly Salary: {prediction[0]:.2f}")

