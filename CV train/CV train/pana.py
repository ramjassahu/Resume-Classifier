import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load the dataset
data = pd.read_csv("your_dataset.csv")  # Replace "your_dataset.csv" with your actual dataset file path

# Data preprocessing
# Here you might need to handle missing values, encode categorical variables, etc.
# For simplicity, let's assume the dataset is already preprocessed

# Define features and target
X = data.drop(columns=["CandidateID", "Performance"])
y = data["Performance"]

# Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize the model
model = RandomForestClassifier(random_state=42)

# Train the model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, predictions)
print("Accuracy:", accuracy)
