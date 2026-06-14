import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def clean_data(df):
    """
    Cleans raw customer data.
    - Resolves negative/invalid age values by replacing them with the median age.
    """
    df_clean = df.copy()
    
    # Check for negative age and replace with median of positive ages
    median_age = df_clean.loc[df_clean['Age'] > 0, 'Age'].median()
    df_clean.loc[df_clean['Age'] <= 0, 'Age'] = median_age
    
    # Ensure columns have correct types
    df_clean['Age'] = df_clean['Age'].astype(int)
    
    return df_clean

def handle_missing_values(df):
    """
    Imputes missing values in the dataset.
    - Imputes numerical missing values with their respective median.
    """
    df_imputed = df.copy()
    
    # List of numerical columns with potential NaNs
    num_cols = ['Annual_Income', 'Spending_Score']
    
    for col in num_cols:
        if df_imputed[col].isnull().any():
            median_val = df_imputed[col].median()
            df_imputed[col] = df_imputed[col].fillna(median_val)
            
    return df_imputed

def encode_categorical(df):
    """
    Encodes categorical features.
    - Maps Gender: 'Male' -> 0, 'Female' -> 1.
    """
    df_encoded = df.copy()
    if 'Gender' in df_encoded.columns:
        # Binary encoding for Gender
        df_encoded['Gender'] = df_encoded['Gender'].map({'Male': 0, 'Female': 1})
        # Fill any missing values in Gender if there are any
        df_encoded['Gender'] = df_encoded['Gender'].fillna(df_encoded['Gender'].mode()[0])
        df_encoded['Gender'] = df_encoded['Gender'].astype(int)
    return df_encoded

def preprocess_pipeline(df):
    """
    Runs the full preprocessing pipeline:
    1. Cleaning (invalid values)
    2. Imputing missing values
    3. Label encoding categorical values
    4. Scaling features using StandardScaler
    
    Returns:
    - df_cleaned: DataFrame containing the cleaned and imputed data (with original categorical values or encoded values, we keep the cleaned/imputed df with categorical representation for visualization/EDA, but also have an encoded/scaled representation).
    - df_features_scaled: numpy array of scaled features.
    - scaler: The fitted StandardScaler object.
    - feature_cols: The names of the features used for modeling.
    """
    # 1. Clean data
    df_processed = clean_data(df)
    
    # 2. Impute missing values
    df_processed = handle_missing_values(df_processed)
    
    # Store a copy of the cleaned df (before label encoding and scaling) for human-readable EDA
    df_cleaned_eda = df_processed.copy()
    
    # 3. Label encode
    df_processed = encode_categorical(df_processed)
    
    # Features for clustering (exclude Customer_ID)
    feature_cols = [
        'Age', 'Gender', 'Annual_Income', 'Spending_Score', 
        'Purchase_Frequency', 'Average_Order_Value', 'Last_Purchase_Days_Ago'
    ]
    
    # 4. Standard scale
    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(df_processed[feature_cols])
    
    # Convert back to DataFrame for easy indexing and metadata preservation
    df_scaled = pd.DataFrame(scaled_array, columns=feature_cols)
    
    return df_cleaned_eda, df_scaled, scaler, feature_cols

if __name__ == '__main__':
    from data_generation import generate_synthetic_data
    df_raw = generate_synthetic_data()
    df_clean, df_scaled, scaler, cols = preprocess_pipeline(df_raw)
    print("Cleaned shape:", df_clean.shape)
    print("Scaled shape:", df_scaled.shape)
    print("Null counts in cleaned:", df_clean.isnull().sum().to_dict())
    print("Preprocessed features head:\n", df_scaled.head())
