# ==================== IMPORT LIBRARIES ====================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import warnings
warnings.filterwarnings('ignore')

# Set style for visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# ==================== LOAD DATA ====================
# Load the dataset
df = pd.read_csv('Banking_data.csv')  # Update path if needed

# Display basic info
print("="*60)
print("DATA OVERVIEW")
print("="*60)
print(f"Dataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print("\nFirst 5 rows:")
print(df.head())
print("\nData types:")
print(df.dtypes)
print("\nMissing values:")
print(df.isnull().sum())

# ==================== DESCRIPTIVE ANALYSIS ====================
print("\n" + "="*60)
print("ANSWERING DESCRIPTIVE QUESTIONS")
print("="*60)

# 1. Age distribution
plt.figure(figsize=(10, 6))
sns.histplot(df['age'], bins=30, kde=True)
plt.title('Distribution of Age Among Clients')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.show()
print(f"Age statistics:\nMean: {df['age'].mean():.2f}, Median: {df['age'].median()}, "
      f"Min: {df['age'].min()}, Max: {df['age'].max()}")

# 2. Job type distribution
plt.figure(figsize=(12, 6))
job_counts = df['job'].value_counts()
sns.barplot(x=job_counts.values, y=job_counts.index)
plt.title('Job Type Distribution')
plt.xlabel('Count')
plt.ylabel('Job Type')
plt.show()

# 3. Marital status distribution
plt.figure(figsize=(8, 6))
marital_counts = df['marital'].value_counts()
plt.pie(marital_counts.values, labels=marital_counts.index, autopct='%1.1f%%', startangle=90)
plt.title('Marital Status Distribution')
plt.show()

# 4. Education level distribution
plt.figure(figsize=(10, 6))
edu_counts = df['education'].value_counts()
sns.barplot(x=edu_counts.values, y=edu_counts.index)
plt.title('Education Level Distribution')
plt.xlabel('Count')
plt.ylabel('Education Level')
plt.show()

# 5. Credit default proportion
default_perc = df['default'].value_counts(normalize=True) * 100
print(f"\n5. Credit Default Proportion:")
print(f"Yes: {default_perc.get('yes', 0):.2f}%")
print(f"No: {default_perc.get('no', 0):.2f}%")

# 6. Balance distribution
plt.figure(figsize=(10, 6))
sns.histplot(df['balance'], bins=50, kde=True)
plt.title('Distribution of Average Yearly Balance')
plt.xlabel('Balance (Euros)')
plt.ylabel('Frequency')
plt.show()
print(f"\nBalance statistics:\nMean: {df['balance'].mean():.2f}, Median: {df['balance'].median()}, "
      f"Std: {df['balance'].std():.2f}")

# 7. Housing loan proportion
housing_perc = df['housing'].value_counts(normalize=True) * 100
print(f"\n7. Housing Loan Proportion:")
print(f"Yes: {housing_perc.get('yes', 0):.2f}%")
print(f"No: {housing_perc.get('no', 0):.2f}%")

# 8. Personal loan proportion
loan_perc = df['loan'].value_counts(normalize=True) * 100
print(f"\n8. Personal Loan Proportion:")
print(f"Yes: {loan_perc.get('yes', 0):.2f}%")
print(f"No: {loan_perc.get('no', 0):.2f}%")

# 9. Communication type distribution
plt.figure(figsize=(8, 6))
contact_counts = df['contact'].value_counts()
sns.barplot(x=contact_counts.values, y=contact_counts.index)
plt.title('Communication Type Distribution')
plt.xlabel('Count')
plt.ylabel('Contact Type')
plt.show()

# 10. Last contact day distribution
plt.figure(figsize=(12, 6))
sns.histplot(df['day'], bins=31, discrete=True)
plt.title('Distribution of Last Contact Day of Month')
plt.xlabel('Day of Month')
plt.ylabel('Frequency')
plt.show()

# 11. Last contact month distribution
plt.figure(figsize=(12, 6))
month_order = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 
               'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
month_counts = df['month'].value_counts().reindex(month_order)
sns.barplot(x=month_counts.index, y=month_counts.values)
plt.title('Last Contact Month Distribution')
plt.xlabel('Month')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.show()

# 12. Duration distribution
plt.figure(figsize=(10, 6))
sns.histplot(df['duration'], bins=50, kde=True)
plt.title('Distribution of Last Contact Duration (Seconds)')
plt.xlabel('Duration (seconds)')
plt.ylabel('Frequency')
plt.show()

# 13. Campaign contacts distribution
plt.figure(figsize=(10, 6))
sns.histplot(df['campaign'], bins=30, kde=True)
plt.title('Distribution of Contacts During Campaign')
plt.xlabel('Number of Contacts')
plt.ylabel('Frequency')
plt.show()
print(f"\nCampaign contacts statistics:\nMean: {df['campaign'].mean():.2f}, "
      f"Median: {df['campaign'].median()}, Max: {df['campaign'].max()}")

# 14. Days since previous contact distribution
plt.figure(figsize=(10, 6))
# Separate previously contacted vs not contacted
pdays_not_contacted = (df['pdays'] == -1).sum()
pdays_contacted = df[df['pdays'] != -1]['pdays']
print(f"\n14. Days Since Previous Contact:")
print(f"Not previously contacted: {pdays_not_contacted} clients ({pdays_not_contacted/len(df)*100:.1f}%)")
if len(pdays_contacted) > 0:
    sns.histplot(pdays_contacted, bins=30, kde=True)
    plt.title('Days Since Last Contact (Previously Contacted Clients)')
    plt.xlabel('Days')
    plt.ylabel('Frequency')
    plt.show()

# 15. Previous contacts distribution
plt.figure(figsize=(10, 6))
sns.histplot(df['previous'], bins=30, kde=True)
plt.title('Distribution of Previous Contacts')
plt.xlabel('Number of Previous Contacts')
plt.ylabel('Frequency')
plt.show()

# 16. Previous campaign outcome distribution
plt.figure(figsize=(10, 6))
poutcome_counts = df['poutcome'].value_counts()
sns.barplot(x=poutcome_counts.values, y=poutcome_counts.index)
plt.title('Previous Campaign Outcome Distribution')
plt.xlabel('Count')
plt.ylabel('Outcome')
plt.show()

# 17. Target variable distribution
plt.figure(figsize=(8, 6))
y_counts = df['y'].value_counts()
plt.pie(y_counts.values, labels=y_counts.index, autopct='%1.1f%%', startangle=90)
plt.title('Term Deposit Subscription Distribution')
plt.show()
print(f"\n17. Target Variable Distribution:")
print(f"Subscribed (yes): {y_counts.get('yes', 0)} ({y_counts.get('yes', 0)/len(df)*100:.2f}%)")
print(f"Not Subscribed (no): {y_counts.get('no', 0)} ({y_counts.get('no', 0)/len(df)*100:.2f}%)")

# ==================== CORRELATION ANALYSIS ====================
print("\n" + "="*60)
print("CORRELATION ANALYSIS")
print("="*60)

# Create a copy for correlation analysis
df_corr = df.copy()

# Encode categorical variables for correlation
label_cols = ['job', 'marital', 'education', 'default', 'housing', 'loan', 
              'contact', 'month', 'poutcome', 'y']
label_encoders = {}
for col in label_cols:
    le = LabelEncoder()
    df_corr[col] = le.fit_transform(df_corr[col].astype(str))
    label_encoders[col] = le

# Calculate correlation with target
correlation_with_target = df_corr.corr()['y'].sort_values(ascending=False)
print("\nCorrelation with Target Variable (y):")
print(correlation_with_target)

# Visualize correlation matrix
plt.figure(figsize=(14, 10))
corr_matrix = df_corr.corr()
sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0)
plt.title('Correlation Matrix')
plt.show()

# Top features correlation
plt.figure(figsize=(10, 8))
top_features = correlation_with_target.abs().sort_values(ascending=False).head(15)
sns.barplot(x=top_features.values, y=top_features.index)
plt.title('Top 15 Features Correlated with Subscription')
plt.xlabel('Absolute Correlation Coefficient')
plt.show()

# ==================== DATA PREPROCESSING ====================
print("\n" + "="*60)
print("DATA PREPROCESSING")
print("="*60)

# Create a copy for modeling
df_model = df.copy()

# Separate features and target
X = df_model.drop('y', axis=1)
y = df_model['y'].map({'yes': 1, 'no': 0})  # Convert to binary

# Identify feature types
numeric_features = ['age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous']
categorical_features = ['job', 'marital', 'education', 'default', 'housing', 'loan', 
                        'contact', 'month', 'poutcome']

# Create preprocessing pipelines
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='unknown')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# Combine transformers
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# ==================== MODEL TRAINING ====================
print("\n" + "="*60)
print("MODEL TRAINING")
print("="*60)

# Split data (time-based split as data is ordered by date)
train_size = int(0.7 * len(X))
X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]

print(f"Training set: {X_train.shape}")
print(f"Testing set: {X_test.shape}")

# Apply preprocessing
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Get feature names after one-hot encoding
cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
cat_features = cat_encoder.get_feature_names_out(categorical_features)
all_features = list(numeric_features) + list(cat_features)

# Initialize models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced'),
    'Random Forest': RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
}

# Train and evaluate models
results = {}
for name, model in models.items():
    print(f"\n{'='*40}")
    print(f"Training {name}")
    print('='*40)
    
    # Train model
    model.fit(X_train_processed, y_train)
    
    # Predictions
    y_pred = model.predict(X_test_processed)
    y_pred_proba = model.predict_proba(X_test_processed)[:, 1]
    
    # Evaluate
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"Confusion Matrix:\n{cm}")
    
    # ROC-AUC
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    
    # Store results
    results[name] = {
        'model': model,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'roc_auc': roc_auc
    }
    
    # Plot ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.3f})')

# Plot all ROC curves
plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves Comparison')
plt.legend()
plt.show()

# ==================== FEATURE IMPORTANCE ====================
print("\n" + "="*60)
print("FEATURE IMPORTANCE ANALYSIS")
print("="*60)

# Get feature importance from Random Forest
rf_model = results['Random Forest']['model']
if hasattr(rf_model, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        'feature': all_features,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False).head(20)
    
    plt.figure(figsize=(12, 8))
    sns.barplot(x='importance', y='feature', data=feature_importance)
    plt.title('Top 20 Feature Importances (Random Forest)')
    plt.xlabel('Importance')
    plt.tight_layout()
    plt.show()
    
    print("\nTop 20 Most Important Features:")
    print(feature_importance.head(20))

# ==================== BUSINESS INSIGHTS ====================
print("\n" + "="*60)
print("BUSINESS INSIGHTS & RECOMMENDATIONS")
print("="*60)

# Analyze subscription rates by key features
insight_features = ['job', 'marital', 'education', 'housing', 'loan', 'contact', 'poutcome']
for feature in insight_features:
    print(f"\nSubscription rate by {feature}:")
    grouped = df.groupby(feature)['y'].value_counts(normalize=True).unstack()
    if 'yes' in grouped.columns:
        print(grouped['yes'].sort_values(ascending=False))
    
    # Visualize for top categories
    if len(df[feature].unique()) <= 10:
        plt.figure(figsize=(10, 6))
        subscription_rate = df.groupby(feature)['y'].apply(lambda x: (x == 'yes').mean()).sort_values(ascending=False)
        sns.barplot(x=subscription_rate.values, y=subscription_rate.index)
        plt.title(f'Subscription Rate by {feature}')
        plt.xlabel('Subscription Rate')
        plt.xlim(0, 1)
        plt.tight_layout()
        plt.show()

print("\n" + "="*60)
print("KEY FINDINGS:")
print("="*60)
print("1. Dataset has strong class imbalance (majority didn't subscribe)")
print("2. 'duration' is highly predictive but not known before call")
print("3. Previous campaign success strongly correlates with subscription")
print("4. Certain job types and education levels show higher conversion")
print("5. Month and contact type influence subscription rates")
print("\nRECOMMENDATIONS:")
print("1. Focus on clients with previous campaign success")
print("2. Target specific job categories with higher conversion rates")
print("3. Optimize call timing based on month/day patterns")
print("4. Use model to prioritize high-probability clients")
print("5. Consider removing 'duration' for real-time prediction")

print("\n" + "="*60)
print("ANALYSIS COMPLETE")
print("="*60)
