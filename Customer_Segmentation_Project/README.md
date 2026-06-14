# Customer Segmentation for E-Commerce Personalization Using Machine Learning

An end-to-end Machine Learning pipeline that generates synthetic customer data, cleans it, performs exploratory data analysis, trains a K-Means clustering model, evaluates clustering performance (Elbow Curve & Silhouette Scores), reduces dimensions using Principal Component Analysis (PCA) for visualization, and dynamically builds an executive business segmentation report.

## Directory Structure

```
Customer_Segmentation_Project/
├── main.py                     # Execution entry point that orchestrates the pipeline
├── requirements.txt            # Python library dependencies
├── README.md                   # Setup and usage guide (this file)
├── dataset/
│   └── customer_data.csv       # Raw generated synthetic customer dataset
├── outputs/
│   ├── clustered_dataset.csv   # Customer dataset with assigned cluster labels
│   ├── trained_model.pkl       # Serialized K-Means clustering model (joblib)
│   ├── elbow_curve.png         # Elbow method graph for cluster selection
│   ├── correlation_heatmap.png # Feature correlation matrix heatmap
│   ├── pca_clusters.png        # 2D PCA visual representation of clusters
│   └── segment_features.png    # Feature distribution boxplots across segments
├── src/
│   ├── __init__.py
│   ├── data_generation.py      # Script to generate realistic synthetic customer profiles
│   ├── preprocessing.py        # Cleaning, missing-value imputation, and standard scaling
│   ├── clustering.py           # K-Means, Silhouette, Elbow calculation, and PCA reduction
│   └── visualization.py        # Custom matplotlib/seaborn visualization functions
└── report/
    └── segmentation_report.md  # Business report with persona profiles and recommendations
```

## Features Analyzed

The customer features generated and processed are:
- **Customer_ID**: Unique identifier (e.g., `CUST-0001`)
- **Age**: Customer age (cleaned of any negative values)
- **Gender**: Categorical (encoded to `0` for Male, `1` for Female)
- **Annual_Income**: Estimated yearly income in USD
- **Spending_Score**: Score assigned by the retailer based on spending behavior (1-100)
- **Purchase_Frequency**: Number of purchases made in the last 12 months
- **Average_Order_Value**: Average amount spent per transaction in USD
- **Last_Purchase_Days_Ago**: Number of days since the customer's last purchase (recency)

## Installation & Setup

1. **Clone or navigate** to the project directory:
   ```bash
   cd Customer_Segmentation_Project
   ```

2. **Install requirements** using `pip` (standard python package manager):
   ```bash
   pip install -r requirements.txt
   ```

## Running the Pipeline

Execute the entire pipeline from generation to report compiling with:
```bash
python main.py
```

Upon running, the script will:
1. Create directories (`dataset/`, `src/`, `outputs/`, `report/`) if they don't exist.
2. Generate `dataset/customer_data.csv` with 1000 records containing simulated personas and minor missing/invalid values.
3. Clean invalid values (e.g., negative ages) and impute missing fields using the feature medians.
4. Calculate and log evaluation metrics (Silhouette Scores for $K = 2 \dots 10$).
5. Select the optimal number of clusters programmatically based on the silhouette score.
6. Train the final K-Means model and serialize it to `outputs/trained_model.pkl`.
7. Apply PCA to project the multidimensional data into 2D space.
8. Save visualizations (heatmap, elbow curve, PCA scatter, and boxplots) in `outputs/`.
9. Output the labeled dataset to `outputs/clustered_dataset.csv`.
10. Generate a detailed markdown executive report (`report/segmentation_report.md`) describing the segments and outlining customized marketing strategies.

## Running the Streamlit Web Application

Launch the interactive web dashboard to explore the pipeline:
```bash
python -m streamlit run app.py
```

This starts a local web server (typically at `http://localhost:8501`) where you can:
- **Upload custom CSVs**: Upload your own customer data with matching features.
- **Load Demo Data**: One-click synthetic data generation for testing.
- **Adjust Clusters (K)**: Slide to change $K$ (from 2 to 10) and watch all visualizations and statistical summaries update in real-time.
- **Inspect Models**: View Elbow Curve and Silhouette score bar charts to check mathematical optimization.
- **Visual Segments**: View 2D PCA plots and boxplots comparing metrics (e.g., Income, Spending Score) per cluster.
- **Export Labeled Data**: Download the final clustered customer database directly from the browser.

## Visualizations Generated

- **elbow_curve.png**: Shows inertia vs. number of clusters to visually check the "elbow" point.
- **correlation_heatmap.png**: Illustrates how features (e.g., Income and Order Value) relate to each other.
- **pca_clusters.png**: Shows a 2D scatter plot of the clusters separated clearly along the principal components.
- **segment_features.png**: Compares demographic and behavioral distributions for each cluster.
