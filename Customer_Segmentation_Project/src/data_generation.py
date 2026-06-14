import os
import numpy as np
import pandas as pd

def generate_synthetic_data(n_samples=1000, seed=42):
    """
    Generates a realistic synthetic customer segmentation dataset.
    
    The dataset has 4 underlying customer profiles:
    1. VIPs: High income, High spending, frequent purchases.
    2. Conservative High-Earners: High income, Low spending, moderate purchases.
    3. Impulsive Spenders: Low income, High spending, younger age.
    4. Mainstream: Average income, Average spending.
    
    Includes some missing values and potential data cleaning opportunities.
    """
    np.random.seed(seed)
    
    # Target sizes for the 4 segments (roughly equal)
    sizes = [n_samples // 4] * 4
    # Adjust last segment if total doesn't match n_samples
    sizes[-1] += n_samples - sum(sizes)
    
    data = []
    
    # Segment 1: VIPs
    # High Income, High Spending, High Frequency, High Order Value, Recent Purchase
    for _ in range(sizes[0]):
        age = int(np.random.normal(38, 8))
        age = np.clip(age, 18, 70)
        gender = np.random.choice(['Male', 'Female'], p=[0.45, 0.55])
        income = float(np.random.normal(105000, 12000))
        spending_score = float(np.random.normal(85, 8))
        spending_score = np.clip(spending_score, 1, 100)
        frequency = int(np.random.normal(32, 6))
        frequency = max(1, frequency)
        aov = float(np.random.normal(320, 50))
        recency = int(np.random.exponential(15))
        recency = np.clip(recency, 1, 365)
        data.append([age, gender, income, spending_score, frequency, aov, recency])
        
    # Segment 2: Conservative High-Earners
    # High Income, Low Spending, Low/Medium Frequency, High Order Value, Older
    for _ in range(sizes[1]):
        age = int(np.random.normal(52, 9))
        age = np.clip(age, 18, 70)
        gender = np.random.choice(['Male', 'Female'], p=[0.50, 0.50])
        income = float(np.random.normal(110000, 15000))
        spending_score = float(np.random.normal(25, 8))
        spending_score = np.clip(spending_score, 1, 100)
        frequency = int(np.random.normal(10, 4))
        frequency = max(1, frequency)
        aov = float(np.random.normal(250, 40))
        recency = int(np.random.normal(90, 30))
        recency = np.clip(recency, 1, 365)
        data.append([age, gender, income, spending_score, frequency, aov, recency])

    # Segment 3: Impulsive Spenders
    # Low Income, High Spending, Medium Frequency, Low Order Value, Younger
    for _ in range(sizes[2]):
        age = int(np.random.normal(24, 4))
        age = np.clip(age, 18, 70)
        gender = np.random.choice(['Male', 'Female'], p=[0.40, 0.60])
        income = float(np.random.normal(32000, 6000))
        spending_score = float(np.random.normal(80, 7))
        spending_score = np.clip(spending_score, 1, 100)
        frequency = int(np.random.normal(22, 5))
        frequency = max(1, frequency)
        aov = float(np.random.normal(65, 15))
        recency = int(np.random.normal(20, 10))
        recency = np.clip(recency, 1, 365)
        data.append([age, gender, income, spending_score, frequency, aov, recency])

    # Segment 4: Mainstream
    # Average Income, Average Spending, Average Frequency, Average Order Value
    for _ in range(sizes[3]):
        age = int(np.random.normal(42, 11))
        age = np.clip(age, 18, 70)
        gender = np.random.choice(['Male', 'Female'], p=[0.48, 0.52])
        income = float(np.random.normal(60000, 10000))
        spending_score = float(np.random.normal(50, 10))
        spending_score = np.clip(spending_score, 1, 100)
        frequency = int(np.random.normal(16, 5))
        frequency = max(1, frequency)
        aov = float(np.random.normal(120, 25))
        recency = int(np.random.normal(45, 15))
        recency = np.clip(recency, 1, 365)
        data.append([age, gender, income, spending_score, frequency, aov, recency])
        
    # Create DataFrame
    columns = [
        'Age', 'Gender', 'Annual_Income', 'Spending_Score', 
        'Purchase_Frequency', 'Average_Order_Value', 'Last_Purchase_Days_Ago'
    ]
    df = pd.DataFrame(data, columns=columns)
    
    # Shuffle the dataset to mix the segments
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    
    # Add Customer_ID
    df.insert(0, 'Customer_ID', [f'CUST-{i+1:04d}' for i in range(n_samples)])
    
    # Introduce some synthetic issues:
    # 1. Missing values (approx 2% missing in Annual_Income and Spending_Score)
    missing_income_idx = np.random.choice(n_samples, size=int(n_samples * 0.02), replace=False)
    missing_spending_idx = np.random.choice(n_samples, size=int(n_samples * 0.025), replace=False)
    
    df.loc[missing_income_idx, 'Annual_Income'] = np.nan
    df.loc[missing_spending_idx, 'Spending_Score'] = np.nan
    
    # 2. A few noisy/invalid entries to demonstrate data cleaning
    # e.g., age of -1 or annual income of 0 or extreme outlier
    # Let's introduce 2 negative age entries and 2 negative income entries
    invalid_age_idx = np.random.choice(n_samples, size=2, replace=False)
    df.loc[invalid_age_idx, 'Age'] = -5
    
    return df

def save_raw_data(df, folder_path='dataset'):
    """Saves the raw dataframe to the specified folder."""
    os.makedirs(folder_path, exist_ok=True)
    file_path = os.path.join(folder_path, 'customer_data.csv')
    df.to_csv(file_path, index=False)
    print(f"Raw data successfully saved to: {file_path}")
    return file_path

if __name__ == '__main__':
    # Test execution
    df = generate_synthetic_data()
    save_raw_data(df)
    print(df.info())
    print(df.head())
