import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("heart.csv")

print("Dataset Loaded Successfully\n")
print(df.head())

# Select features
X = df[['age', 'chol', 'trestbps', 'thalach']]
y = df['target']

# Train model
model = LogisticRegression()
model.fit(X, y)

print("\nModel Trained Successfully")

# Prediction
new_patient = [[50, 260, 150, 140]]

result = model.predict(new_patient)

if result[0] == 1:
    print("\nPrediction: HIGH RISK of Heart Disease")
else:
    print("\nPrediction: LOW RISK of Heart Disease")

import plotly.express as px

#Graph1 (Distribution)
fig1 = px.histogram(df, x="target", color="target", title="Heart Disease Distribution")
fig1.show()

#Graph2(Age vs Disease)
fig2 = px.scatter(df, x="age", y="target",
                  color="target",
                  title="Age vs Heart Disease")
fig2.show()

#Graph3(Cholestrol)
fig3 = px.box(df, x="target", y="chol",
              title="Cholesterol vs Heart Disease")
fig3.show()

#Graph4(BP vs HeartRate)
fig4 = px.scatter(df, x="trestbps", y="thalach",
                  color="target",
                  title="Blood Pressure vs Heart Rate")
fig4.show()

# Graph
df['target'].value_counts().plot(kind='bar')
plt.title("Heart Disease Distribution")
plt.xlabel("0 = No Disease, 1 = Disease")
plt.ylabel("Count")

plt.show()