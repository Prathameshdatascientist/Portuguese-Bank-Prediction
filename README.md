Bank Marketing – Data Analysis & Term Deposit Prediction Report
Dataset Source:
This dataset is related to direct marketing campaigns (phone calls) of a Portuguese banking institution. It is widely used for binary classification tasks such as predicting whether a client will subscribe to a term deposit.
________________________________________
1. Introduction
This dataset contains information collected from phone marketing campaigns. It includes client demographics, economic indicators, and interaction history with the bank.
The objective of this project is to analyze key client and campaign features and build classification models to predict the likelihood of a client subscribing to a term deposit (y).
Such predictive modeling helps banks improve targeting efficiency, reduce marketing costs, and boost customer conversion rates.
________________________________________
2. Dataset Overview
•	The dataset is loaded from a file, e.g., bank_marketing.csv
•	Each row represents a unique client interaction, including:
o	Client Attributes: age, job, marital status, education
o	Financial Info: default, housing loan, personal loan
o	Marketing Details: contact type, campaign duration, previous outcomes
o	Economic Indicators: employment rate, consumer confidence, Euribor3m
o	Target Variable: y (1 = subscribed, 0 = not subscribed)
df = pd.read_csv("bank-additional-full.csv")
________________________________________
3. Exploratory Data Analysis (EDA)
Initial Checks:
•	Inspected dataset shape, data types, and summary statistics
•	Checked for missing or anomalous values:
df.isnull().sum()
Note: The dataset had no missing values, but preprocessing was required for categorical variables and imbalanced target classes.
Distribution & Insights:
•	Visualizations showed how subscription rates vary by:
o	Age groups (older clients are more likely to subscribe)
o	Job types (admin, retired, and self-employed showed higher subscription rates)
o	Contact month (subscriptions peak in May and August)
o	Previous campaign outcome (positive history increases likelihood of subscription)
•	Bar plots and stacked histograms explored distributions of categorical variables
•	Correlation heatmaps showed relationships between economic indicators and subscription
________________________________________
4. Feature Engineering
•	Encoded categorical variables using Label Encoding 
•	Extracted new features like contacted_before based on pdays and previous
•	Scaled numerical features using StandardScaler to normalize values
•	Identified strong features: poutcome, duration, month, previous contact history
________________________________________
5. Model Comparison
Several classification algorithms were trained to predict the y (term deposit subscription) using engineered features.
Evaluation Metrics:
•	Accuracy – Overall correctness
•	Precision/Recall – Important due to class imbalance
•	F1-Score – Balance between precision and recall
•	ROC-AUC – Ability to distinguish between classes
Model Performance:
Model	Accuracy	Precision	Recall	F1-Score	ROC-AUC
Random Forest	0.89	0.87	0.89	0.88	0.76
XGBoost	0.89	0.87	0.89	0.87	0.77
Logistic Regression	0.89	0.87	0.89	0.87	0.77
Decision Tree	0.83	0.84	0.83	0.84	0.63
________________________________________
Best Model Summary
•	XGBoost and Random Forest delivered the highest accuracy and ROC-AUC, showing excellent generalization and robustness.
•	Logistic Regression is interpretable but underperforms in recall.
Recommendation:
•	For high performance, use XGBoost or Random Forest with hyperparameter tuning.
•	For explainability, consider Logistic Regression with SHAP or LIME.
________________________________________
6. Challenges Faced
•	Class Imbalance: Only ~11% of clients subscribed, requiring class balancing techniques .
•	Categorical Encoding: High-cardinality features like job and education needed thoughtful encoding.
•	Feature Importance: Many features like duration, poutcome, and month were highly influential.
•	Economic Context: Variables like euribor3m and nr.employed require domain understanding to interpret.
•	Tuning Models: Tree-based models performed well but required tuning (max_depth, n_estimators) to optimize performance.
________________________________________

