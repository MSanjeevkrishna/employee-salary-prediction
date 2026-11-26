import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Load the data
df = pd.read_csv("job_salary_prediction_dataset.csv")

# 2. Encoding Text to Numbers
edu_map = {'High School': 1, 'Diploma': 2, 'Bachelor': 3, 'Master': 4, 'PhD': 5}
size_map = {'Startup': 1, 'Small': 2, 'Medium': 3, 'Large': 4, 'Enterprise': 5}
remote_map = {'No': 1, 'Hybrid': 2, 'Yes': 3}

df['education_level'] = df['education_level'].map(edu_map)
df['company_size'] = df['company_size'].map(size_map)
df['remote_work'] = df['remote_work'].map(remote_map)

# One-hot encode the columns that have no natural order
df = pd.get_dummies(df, columns=['job_title', 'industry', 'location'], dtype=int)

# 3. Split the Data
X = df.drop('salary', axis=1)
y = df['salary']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train the Model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Evaluate and Visualize (using Matplotlib)
predictions = model.predict(X_test)
print(f"R2 Score: {r2_score(y_test, predictions):.2f}")
print(f"Average Error: ${mean_absolute_error(y_test, predictions):,.2f}")

plt.scatter(y_test, predictions, alpha=0.3, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title('Actual vs Predicted Salaries')
plt.xlabel('Actual Salary ($)')
plt.ylabel('Predicted Salary ($)')
plt.savefig('salary_prediction_results.png', bbox_inches='tight')

# 6. Specific Prediction (using NumPy)
custom_input = pd.DataFrame(np.zeros((1, len(X.columns))), columns=X.columns)
employee = {
    'experience_years': 5, 'education_level': edu_map['Master'], 'skills_count': 10,
    'company_size': size_map['Medium'], 'remote_work': remote_map['Hybrid'], 'certifications': 1,
    'job_title_Data Scientist': 1, 'industry_Technology': 1, 'location_India': 1
}
for column, value in employee.items():
    custom_input[column] = value
final_pred = model.predict(custom_input)

print(f"\nPredicted Salary for new employee: ${final_pred[0]:,.2f}")