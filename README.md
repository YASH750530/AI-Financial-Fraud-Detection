
# AI-Based Financial Fraud Detection System

## ðŸš€ Live Demo

**Live Application:**  
[AI Financial Fraud Detection System](https://ai-financial-fraud-detection-r3uw.onrender.com/)

Try the deployed application to test financial transactions and view fraud detection predictions.

## 1. Project Overview
The AI-Based Financial Fraud Detection System is a machine learning project designed to identify fraudulent and genuine financial transactions.

It uses machine learning algorithms to analyze transaction data and predict whether a transaction is fraudulent or genuine.

## 2. Technologies Used
- Python
- Machine Learning
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Flask
- HTML
- CSS

## 3. Machine Learning Algorithms
- Logistic Regression
- Random Forest Classifier

## 4. Dataset Information
- Total Transactions: 284,807
- Genuine Transactions: 284,315
- Fraudulent Transactions: 492
- Total Features: 30
- Target Column: Class

## 5. Model Performance

| Algorithm | Accuracy |
|---|---:|
| Logistic Regression | 99.9157% |
| Random Forest | 99.9491% |

Random Forest achieved better overall accuracy in the evaluated test set.

### Random Forest Confusion Matrix

- True Genuine: 56,856
- False Fraud: 8
- Missed Fraud: 21
- Correct Fraud: 77

## 6. Project Features
- Transaction dataset analysis
- Data preprocessing
- Feature scaling
- Machine learning model training
- Fraud and genuine transaction prediction
- Flask-based web application
- Model performance visualization
- Confusion matrix visualization

## 7. Project Visualizations

### Fraud Distribution
![Fraud Distribution](outputs/fraud_distribution.png)

### Model Comparison
![Model Comparison](outputs/model_comparison.png)

### Confusion Matrix
![Confusion Matrix](outputs/confusion_matrix.png)

### Transaction Amount Analysis
![Amount Analysis](outputs/amount_analysis.png)

### Feature Correlation
![Feature Correlation](outputs/feature_correlation.png)

## 7. Project Structure
AI-Fraud-Detection/
|
|-- data/
|   |-- creditcard.csv
|
|-- outputs/
|   |-- fraud_model.pkl
|   |-- scaler.pkl
|   |-- model_comparison.png
|   |-- confusion_matrix.png
|
|-- templates/
|   |-- index.html
|
|-- static/
|   |-- style.css
|
|-- analyze_data.py
|-- check_dataset.py
|-- preprocess_data.py
|-- train_model.py
|-- app.py
|-- requirements.txt
|-- README.md

## 8. How to Run the Project

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Train the Model
```bash
python train_model.py
```

### Run Flask Application
```bash
python app.py
```

Open in browser:

http://127.0.0.1:5000

## 9. Future Enhancements
- Real-time transaction monitoring
- Improved fraud detection recall
- Interactive analytics dashboard
- Deployment on cloud platforms

## 10. Conclusion
This project demonstrates how machine learning can help identify suspicious financial transactions. It combines machine learning algorithms with a Flask web application to provide an interactive fraud detection system.

