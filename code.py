# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load the dataset
df=pd.read_csv("dataset1.csv")
print(df.head())
print(df.shape)
print(df.info())
print(df.describe())
print(df.isnull().sum())

# Separate independent features (X) and target variable (y)
X = df.drop("price_range", axis=1)
y = df["price_range"]

# Split dataset into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Random Forest model
model = RandomForestClassifier()

# Train the model using training data
model.fit(X_train, y_train)

# Make predictions using test data
y_pred = model.predict(X_test)

# Calculate model accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Print detailed classification report
print("Classification Report:\n", classification_report(y_test, y_pred))

# Plot Feature Importance Graph
importances = model.feature_importances_
features = X.columns

plt.figure(figsize=(10,6))
plt.barh(features, importances)
plt.xlabel("Importance")
plt.title("Feature Importance")
plt.show()

plt.figure(figsize=(6,4))
df["price_range"].value_counts().plot(kind="bar")
plt.title("Distribution of Price Range")
plt.xlabel("Price Category")
plt.ylabel("Count")
plt.show()