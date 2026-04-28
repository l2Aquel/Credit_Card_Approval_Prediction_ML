# Credit_Card_Approval_Prediction_ML

## 1. Project Title / Headline  
A machine learning project that predicts whether a credit card application will be approved or rejected using various classification algorithms and hyperparameter tuning.

## 2. Short Description / Purpose  
This project builds and compares multiple machine learning models to predict credit card approval status based on applicant features. The analysis includes comprehensive data exploration, feature engineering, and model evaluation using techniques like Grid Search for hyperparameter optimization.

## 3. Tech Stack  
- **Python** - Data analysis and modeling
- **Pandas/Numpy** - Data loading, exploration, and preprocessing
- **Matplotlib & Seaborn** – Exploratory visualizations 
- **Scikit-learn** – Model training, GridSearchCV tuning and evaluation
- **File Format** – `.ipynb` and `.csv`

## 4. Data Source  
- Source: [Kaggle – Credit card Details](https://www.kaggle.com/datasets/rohitudageri/credit-card-details)
- Tables:
  - Credit_card.csv: Contains 1,549 applicant records with 18 features
  - Credit_card_label.csv: Contains approval/rejection labels
- Volume: 1,549 credit card applications with 18 features including demographics, financial status, and employment details.
- Target Variable: label (0: Credit Rejected, 1: Credit Approved)
- Feature Variables: Education, Annual Income, Car Owner, Property Owner
  
## 5. Exploratory Data Analysis
Data Cleaning:
- Dropped irrelevant features (Type_Occupation)
- Handled missing values
- Removed duplicate records

Income Analysis:
- Average income distribution by gender
- Income variation by education level and employment type

Demographics Visualization:
- Credit approval distribution (pie chart)
- Income variation by marital status and education (box plots)
- Birthday count distribution by gender (violin plot)
- Family members distribution by marital status

## 6. Data Preprocessing
- Feature Selection: Selected 4 key features for model training: Car_Owner, Propert_Owner, Annual_income, EDUCATION 
- Encoding: Applied LabelEncoder to categorical variables
- Train-Test Split: 80-20 split for model evaluation
- Feature Scaling: Used StandardScaler for feature normalization

## 7. Models Trained & Compared
The project implements and evaluates 7 different classification algorithms:
- Logistic Regression
  - Baseline linear classifier
  - Fast training and inference
- K-Nearest Neighbors (KNN)
  - Grid Search Parameters:
    - n_neighbors: [3, 5, 7, 9, 11]
    - weights: [uniform, distance]
    - algorithm: [auto, kd_tree]
- Support Vector Machine (SVM)
  - Grid Search Parameters:
    - C: [0.01, 0.1, 0.5, 1]
    - kernel: [linear, rbf, poly]
- Decision Tree Classifier
  - Grid Search Parameters:
    - criterion: [gini, entropy]
    - splitter: [best, random]
    - max_depth: [None, 10, 20, 30, 40, 50]
    - min_samples_split: [2, 5, 10]
    - min_samples_leaf: [1, 2, 4]
- Random Forest Classifier
  - Grid Search Parameters:
    - n_estimators: [32, 64, 128, 256]
    - max_features: [2, 3, 4]
    - bootstrap: [True, False]
    - oob_score: [True, False]
- AdaBoost Classifier
  - Grid Search Parameters:
    - n_estimators: [50, 100, 200]
    - learning_rate: [0.01, 0.1, 1, 10]
- XGBoost Classifier
  - Grid Search Parameters:
    - n_estimators: [20, 40, 60, 80, 100, 500, 1000]
    - learning_rate: [0.01, 0.1, 0.2, 0.3]
    - max_depth: [4, 5, 7]

## 7. Key Findings
- Feature Importance: Car ownership, property ownership, and annual income are key predictors
- Model Performance: Ensemble methods (XGBoost, Random Forest) typically outperform traditional algorithms
- Data Balance: The dataset shows a class distribution that is analyzed through visualization
- Hyperparameter Tuning: GridSearchCV identified optimal parameters for each model

