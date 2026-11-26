# Employee Salary Prediction System

## 📌 Project Overview
This project uses a dataset of 250,000 records to predict employee salaries based on features like experience, education, job title, and location. It demonstrates the use of supervised learning (Regression) to solve a real-world business problem.

## 🛠️ Technologies Used
* **Python**: Core programming language.
* **Pandas**: For data cleaning and manipulation.
* **NumPy**: For numerical operations and formatting custom inputs.
* **Scikit-Learn**: For data splitting and Linear Regression.
* **Matplotlib**: For generating performance visualizations.

## 📊 Data Processing
* **Ordinal Encoding**: Manually mapped 'Education Level', 'Company Size', and 'Remote Work' to numerical scales to preserve their natural rank.
* **One-Hot Encoding**: Converted 'Job Title', 'Industry', and 'Location' into separate 0/1 columns, since they have no natural order.
* **Train-Test Split**: Divided the dataset into 80% Training and 20% Testing sets to ensure model generalization.

## 📈 Results
* **R2 Score**: 0.95
* **Mean Absolute Error (MAE)**: $6,154.61
* **Visualization**: The project generates `salary_prediction_results.png`, which compares actual and predicted salaries.

![Actual vs Predicted Salaries](./salary_prediction_results.png)

Switching from label encoding to one-hot encoding for the unordered columns improved the R2 score from 0.50 to 0.95.

## 🚀 How to Run
1. Ensure `job_salary_prediction_dataset.csv` is in the same directory.
2. Install the libraries: `pip install pandas numpy scikit-learn matplotlib`
3. Run the script: `python prediction_system.py`
4. View the console for performance metrics and the custom prediction.
5. Check the generated PNG for the result plot.