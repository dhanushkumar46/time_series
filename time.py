import numpy as np
import matplotlib.pyplot as plt
hours = np.array([1, 2, 3, 4, 5, 6, 7, 8])
marks = np.array([30, 35, 40, 50, 60, 65, 75, 85])
n = len(hours)
mean_x = np.sum(hours) / n
mean_y = np.sum(marks) / n
numerator = 0
denominator = 0
for i in range(n):
    numerator += (hours[i] - mean_x) * (marks[i] - mean_y)
    denominator += (hours[i] - mean_x) ** 2
m = numerator / denominator
c = mean_y - m * mean_x
print("Slope (m):", m)
print("Intercept (c):", c)
def predict(x):
    return m * x + c
study_hours = float(input("\nEnter study hours: "))
predicted_marks = predict(study_hours)
print(f"Predicted Marks: {predicted_marks:.2f}")
y_pred = []
for x in hours:
    y_pred.append(predict(x))
y_pred = np.array(y_pred)
ss_total = np.sum((marks - mean_y) ** 2)
ss_residual = np.sum((marks - y_pred) ** 2)
r2_score = 1 - (ss_residual / ss_total)
print("Model Accuracy (R² Score):", r2_score)
plt.scatter(hours, marks, label="Actual Data")
plt.plot(hours, y_pred, label="Regression Line")
plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.title("Student Marks Prediction (Manual Linear Regression)")
plt.legend()
plt.show()
