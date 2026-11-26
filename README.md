# Employee Salary Prediction System

## 📌 Project Overview
This project uses a dataset of 250,000 records to predict employee salaries based on features like experience, education, job title, and location. It demonstrates the use of supervised learning (Regression) to solve a real-world business problem.

## 🛠️ Technologies Used
* **Python**: Core programming language.
* **Pandas**: For data cleaning and manipulation.
* **NumPy**: For numerical operations and formatting custom inputs.
* **Scikit-Learn**: For Label Encoding, Data Splitting, and Linear Regression.
* **Matplotlib**: For generating performance visualizations.

## 📊 Data Processing
* **Ordinal Encoding**: Manually mapped 'Education Level', 'Company Size', and 'Remote Work' to numerical scales to preserve their natural rank.
* **Label Encoding**: Automatically converted 'Job Title', 'Industry', and 'Location' into unique numerical IDs.
* **Train-Test Split**: Divided the dataset into 80% Training and 20% Testing sets to ensure model generalization.

## 📈 Results
* **R2 Score**: 0.50
* **Mean Absolute Error (MAE)**: $20,810.60
* **Visualization**: The project generates `salary_prediction_results.png`, which shows the correlation between actual and predicted salaries.

## 🚀 How to Run
1. Ensure `job_salary_prediction_dataset.csv` is in the same directory.
2. Run the script: `python prediction_system.py`
3. View the console for performance metrics and the custom prediction.
4. Check the generated PNG for the result plot.
