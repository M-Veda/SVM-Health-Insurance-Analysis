# SVM Implementation on Health Insurance Dataset
# Dataset: https://www.kaggle.com/datasets/sureshgupta/health-insurance-data-set

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Load the dataset
# Dataset path: C:\Users\saite\OneDrive\Documents\HealthInsurance_Dataset.xlsx

file_path = r"C:\Users\saite\OneDrive\Desktop\Health_Insurance\HealthInsurance_Dataset.xlsx"

try:
    # Read Excel file
    df = pd.read_excel(file_path)
    print("Dataset loaded successfully from Excel file!")
except FileNotFoundError:
    print(f"Error: File not found at '{file_path}'")
    print("Please check if the file exists at the specified location.")
    exit()
except Exception as e:
    print(f"Error loading file: {e}")
    print("Make sure you have openpyxl installed: pip install openpyxl")
    exit()

# Display basic information
print("\n" + "="*60)
print("DATASET OVERVIEW")
print("="*60)
print("\nFirst few rows:")
print(df.head())
print("\nDataset Shape:", df.shape)
print("\nColumn Names:")
print(df.columns.tolist())
print("\nData Types:")
print(df.dtypes)
print("\nMissing Values:")
print(df.isnull().sum())
print("\nBasic Statistics:")
print(df.describe())

# Check unique values for categorical columns
print("\n" + "="*60)
print("CATEGORICAL FEATURES ANALYSIS")
print("="*60)
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    print(f"\n{col}: {df[col].unique()}")
    print(f"Value counts:\n{df[col].value_counts()}")

# Data Preprocessing
print("\n" + "="*60)
print("DATA PREPROCESSING")
print("="*60)

# Handle missing values if any
if df.isnull().sum().sum() > 0:
    print("\nHandling missing values...")
    # For numerical columns: fill with median
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)
    
    # For categorical columns: fill with mode
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0], inplace=True)
    print("Missing values handled!")
else:
    print("\nNo missing values found!")

# Identify the target column (usually 'claim' or 'insuranceclaim')
# Adjust based on actual column name in your dataset
target_col = None
for possible_target in ['claim', 'insuranceclaim', 'insurance_claim', 'Claim', 'InsuranceClaim']:
    if possible_target in df.columns:
        target_col = possible_target
        break

if target_col is None:
    print("\nWarning: Target column not automatically detected.")
    print("Available columns:", df.columns.tolist())
    print("Please specify the target column name in the code.")
    # Use the last column as target by default
    target_col = df.columns[-1]
    print(f"Using '{target_col}' as target column.")

print(f"\nTarget column: '{target_col}'")

# Check if target is continuous (regression) or categorical (classification)
if df[target_col].dtype in ['float64', 'int64'] and df[target_col].nunique() > 50:
    print(f"\n'{target_col}' appears to be continuous (has {df[target_col].nunique()} unique values).")
    print("Converting to binary classification problem...")
    
    # Create binary target based on median
    median_claim = df[target_col].median()
    df['claim_category'] = (df[target_col] > median_claim).astype(int)
    
    print(f"\nMedian claim amount: ${median_claim:,.2f}")
    print(f"Created binary target: 0 = Low Claim (≤ ${median_claim:,.2f}), 1 = High Claim (> ${median_claim:,.2f})")
    
    target_col = 'claim_category'
    
    # Also try binning into multiple categories
    print("\nAlternatively, creating 3 categories (Low, Medium, High)...")
    df['claim_category_3'] = pd.cut(df['claim'], bins=3, labels=['Low', 'Medium', 'High'])
    print(f"3-category distribution:\n{df['claim_category_3'].value_counts().sort_index()}")

print(f"\nFinal target distribution:\n{df[target_col].value_counts()}")

# Separate features and target
y = df[target_col]
X = df.drop(columns=[col for col in ['claim', 'claim_category', 'claim_category_3'] if col in df.columns])

# Encode categorical variables
print("\nEncoding categorical variables...")
label_encoders = {}
for col in X.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le
    print(f"  - Encoded: {col}")

# Encode target if it's categorical
if y.dtype == 'object':
    le_target = LabelEncoder()
    y = le_target.fit_transform(y)
    print(f"  - Encoded target: {target_col}")
    print(f"    Classes: {le_target.classes_}")

print("\nFeatures after encoding:")
print(X.head())
print("\nFeature names:", X.columns.tolist())

# Split the data into training and testing sets
print("\n" + "="*60)
print("TRAIN-TEST SPLIT")
print("="*60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")
print(f"Number of features: {X_train.shape[1]}")

# Feature Scaling (Critical for SVM)
print("\nApplying feature scaling...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Feature scaling completed!")

# Train SVM Model
print("\n" + "="*60)
print("TRAINING SVM MODEL")
print("="*60)

print("\nTraining SVM with RBF kernel...")
svm_model = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
svm_model.fit(X_train_scaled, y_train)
print("Training completed!")

# Make predictions
y_pred = svm_model.predict(X_test_scaled)

# Model Evaluation
print("\n" + "="*60)
print("MODEL EVALUATION")
print("="*60)

accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Visualize Confusion Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True)
plt.title(f'Confusion Matrix - SVM on Health Insurance Dataset\nAccuracy: {accuracy:.4f}')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix_health_insurance.png', dpi=300, bbox_inches='tight')
print("\n✓ Confusion matrix saved as 'confusion_matrix_health_insurance.png'")
plt.show()

# Support Vector Information
print("\n" + "="*60)
print("SUPPORT VECTOR ANALYSIS")
print("="*60)
print(f"Number of support vectors: {len(svm_model.support_vectors_)}")
print(f"Support vectors per class: {svm_model.n_support_}")
print(f"Total support vectors: {sum(svm_model.n_support_)}")

# Compare Different Kernels
print("\n" + "="*60)
print("KERNEL COMPARISON")
print("="*60)

kernels = ['linear', 'rbf', 'poly', 'sigmoid']
kernel_results = {}

for kernel in kernels:
    print(f"\nTraining SVM with {kernel.upper()} kernel...")
    svm = SVC(kernel=kernel, C=1.0, random_state=42)
    svm.fit(X_train_scaled, y_train)
    y_pred_kernel = svm.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred_kernel)
    kernel_results[kernel] = acc
    print(f"  Accuracy: {acc:.4f}")

# Visualize kernel comparison
plt.figure(figsize=(10, 6))
colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']
bars = plt.bar(kernel_results.keys(), kernel_results.values(), color=colors, edgecolor='black', linewidth=1.5)
plt.xlabel('Kernel Type', fontsize=12, fontweight='bold')
plt.ylabel('Accuracy', fontsize=12, fontweight='bold')
plt.title('SVM Performance Comparison: Different Kernels', fontsize=14, fontweight='bold')
plt.ylim([0, 1.1])
plt.grid(axis='y', alpha=0.3, linestyle='--')

# Add value labels on bars
for i, (kernel, acc) in enumerate(kernel_results.items()):
    plt.text(i, acc + 0.02, f'{acc:.4f}', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('kernel_comparison_health_insurance.png', dpi=300, bbox_inches='tight')
print("\n✓ Kernel comparison saved as 'kernel_comparison_health_insurance.png'")
plt.show()

print(f"\nBest performing kernel: {max(kernel_results, key=kernel_results.get).upper()} "
      f"with accuracy: {max(kernel_results.values()):.4f}")

# Feature Importance (for linear kernel only)
print("\n" + "="*60)
print("FEATURE IMPORTANCE (Linear Kernel)")
print("="*60)

svm_linear = SVC(kernel='linear', C=1.0, random_state=42)
svm_linear.fit(X_train_scaled, y_train)

# Get feature importance from linear kernel coefficients
if len(np.unique(y)) == 2:  # Binary classification
    feature_importance = np.abs(svm_linear.coef_[0])
    feature_names = X.columns
    
    # Create feature importance dataframe
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': feature_importance
    }).sort_values('Importance', ascending=False)
    
    print("\nTop 10 Important Features:")
    print(importance_df.head(10))
    
    # Visualize feature importance
    plt.figure(figsize=(10, 6))
    top_n = min(15, len(importance_df))
    plt.barh(range(top_n), importance_df['Importance'].head(top_n), color='teal')
    plt.yticks(range(top_n), importance_df['Feature'].head(top_n))
    plt.xlabel('Importance (Absolute Coefficient Value)', fontweight='bold')
    plt.ylabel('Features', fontweight='bold')
    plt.title(f'Top {top_n} Feature Importance (Linear SVM)', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('feature_importance_health_insurance.png', dpi=300, bbox_inches='tight')
    print("\n✓ Feature importance saved as 'feature_importance_health_insurance.png'")
    plt.show()

# Example Prediction
print("\n" + "="*60)
print("EXAMPLE PREDICTION")
print("="*60)

# Take first row from test set as example
sample_index = 0
sample = X_test.iloc[[sample_index]]
sample_scaled = scaler.transform(sample)
prediction = svm_model.predict(sample_scaled)
actual = y_test.iloc[sample_index]

print("\nSample Input Features:")
for col in sample.columns:
    print(f"  {col}: {sample[col].values[0]}")

print(f"\nPredicted: {prediction[0]}")
print(f"Actual: {actual}")
print(f"Prediction: {'✓ CORRECT' if prediction[0] == actual else '✗ INCORRECT'}")

# Final Summary
print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print(f"\n✓ Dataset: Health Insurance Dataset")
print(f"✓ Total samples: {len(df)}")
print(f"✓ Features: {X.shape[1]}")
print(f"✓ Best Model: SVM with {max(kernel_results, key=kernel_results.get).upper()} kernel")
print(f"✓ Best Accuracy: {max(kernel_results.values()):.4f} ({max(kernel_results.values())*100:.2f}%)")
print(f"\n✓ All visualizations saved successfully!")
print("\n" + "="*60)