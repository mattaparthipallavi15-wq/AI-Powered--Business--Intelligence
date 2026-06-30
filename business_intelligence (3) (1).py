import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("sales_data.csv")

# Display dataset
print("\n========== BUSINESS SALES DATA ==========\n")
print(data)

# Business Intelligence Analysis
total_sales = data["Sales"].sum()
total_profit = data["Profit"].sum()
average_sales = data["Sales"].mean()

best_product = data.loc[data["Sales"].idxmax(), "Product"]

print("\n========== BUSINESS INSIGHTS ==========")
print(f"Total Sales      : {total_sales}")
print(f"Total Profit     : {total_profit}")
print(f"Average Sales    : {average_sales:.2f}")
print(f"Best Product     : {best_product}")

# AI Prediction using Linear Regression
X = data[["Month"]]
y = data["Sales"]

model = LinearRegression()
model.fit(X, y)

future_month = [[13]]
predicted_sales = model.predict(future_month)

print("\n========== AI PREDICTION ==========")
print(f"Predicted Sales for Month 13 : {predicted_sales[0]:.2f}")

# Plot Sales Graph
plt.figure(figsize=(8,5))
plt.plot(data["Month"], data["Sales"], marker='o', label="Actual Sales")
plt.scatter(13, predicted_sales, label="Predicted Sales")
plt.title("Business Sales Analysis")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)

plt.show()