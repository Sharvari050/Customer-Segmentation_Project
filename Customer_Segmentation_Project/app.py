import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io
import os
import joblib

# Import modular pipeline functions
from src.data_generation import generate_synthetic_data
from src.preprocessing import preprocess_pipeline
from src.clustering import calculate_elbow, calculate_silhouette_scores, train_kmeans, run_pca, save_model

# Page configuration
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        font-size: 1.1rem;
        color: #555;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #333;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #eee;
        padding-bottom: 0.3rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 1rem;
        border: 1px solid #e9ecef;
        text-align: center;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: bold;
        color: #0D47A1;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #6c757d;
    }
</style>
""", unsafe_allow_html=True)

# App Title & Intro
st.markdown('<div class="main-title">Customer Segmentation for E-Commerce Personalization</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">An interactive Machine Learning dashboard to clean data, run K-Means clustering, visualize customer personas, and export target marketing lists.</div>', unsafe_allow_html=True)

# Helper function to assign names dynamically
def get_segment_names(summary_df, overall_median_income, overall_median_spending):
    names = {}
    for idx, row in summary_df.iterrows():
        income = row['Annual_Income']
        spending = row['Spending_Score']
        
        if income > overall_median_income and spending > overall_median_spending:
            names[idx] = "VIP / Premium Loyalists"
        elif income > overall_median_income and spending <= overall_median_spending:
            names[idx] = "Conservative Affluent"
        elif income <= overall_median_income and spending > overall_median_spending:
            names[idx] = "Impulsive Spenders"
        else:
            names[idx] = "Mainstream Value Seekers"
            
    # Fallback to avoid duplicates if centers are close
    if len(set(names.values())) < len(names):
        names = {i: f"Segment {i}" for i in summary_df.index}
    return names

# --- SIDEBAR CONTROL PANEL ---
st.sidebar.title("⚙️ Control Panel")

# 1. File Upload
uploaded_file = st.sidebar.file_uploader("Upload Customer CSV File", type=["csv"])
use_demo = st.sidebar.button("Use Demo Synthetic Dataset")

# Load data based on selection
@st.cache_data
def get_data(file_upload=None, trigger_demo=False):
    if file_upload is not None:
        try:
            df = pd.read_csv(file_upload)
            return df, "Uploaded Dataset"
        except Exception as e:
            st.error(f"Error loading uploaded file: {e}")
            
    # Default/Demo data
    df = generate_synthetic_data(n_samples=1000, seed=42)
    return df, "Synthetic Demo Dataset"

# Fetch dataframe
if uploaded_file is not None:
    raw_df, dataset_name = get_data(uploaded_file)
else:
    raw_df, dataset_name = get_data(trigger_demo=use_demo)

st.sidebar.info(f"Loaded: **{dataset_name}** ({raw_df.shape[0]} rows)")

# 2. Hyperparameter Slider
st.sidebar.subheader("Clustering Configuration")
selected_k = st.sidebar.slider(
    "Number of Clusters (K)", 
    min_value=2, 
    max_value=10, 
    value=4, 
    help="Adjust this slider to control the number of customer segments generated."
)

# Run Preprocessing
with st.spinner("Preprocessing dataset..."):
    # Preprocess
    df_cleaned, df_scaled, scaler, feature_cols = preprocess_pipeline(raw_df)

# Run Clustering (Dynamic training based on slider)
with st.spinner("Running K-Means Clustering..."):
    kmeans_model, labels = train_kmeans(df_scaled, n_clusters=selected_k)
    # Save the trained model to outputs folder just in case
    os.makedirs('outputs', exist_ok=True)
    joblib.dump(kmeans_model, 'outputs/trained_model.pkl')

# Run PCA
df_pca, pca = run_pca(df_scaled, n_components=2)
df_pca['Cluster'] = labels

# Combine cleaned data with cluster labels
df_clustered = df_cleaned.copy()
df_clustered['Cluster'] = labels

# Calculate Segment Statistics
gender_grouped = df_clustered.groupby('Cluster')['Gender'].value_counts(normalize=True).unstack().fillna(0) * 100
female_pct = gender_grouped.get('Female', pd.Series(0, index=df_clustered['Cluster'].unique()))

summary_stats = df_clustered.groupby('Cluster').agg({
    'Customer_ID': 'count',
    'Age': 'mean',
    'Annual_Income': 'mean',
    'Spending_Score': 'mean',
    'Purchase_Frequency': 'mean',
    'Average_Order_Value': 'mean',
    'Last_Purchase_Days_Ago': 'mean'
}).rename(columns={'Customer_ID': 'Customer_Count'})

summary_stats['Female_%'] = summary_stats.index.map(female_pct)
summary_stats['Percentage_of_Total'] = (summary_stats['Customer_Count'] / len(df_clustered)) * 100

overall_median_income = df_cleaned['Annual_Income'].median()
overall_median_spending = df_cleaned['Spending_Score'].median()
segment_names = get_segment_names(summary_stats, overall_median_income, overall_median_spending)
summary_stats['Segment_Name'] = summary_stats.index.map(segment_names)

# Save clustered dataset to disk
df_clustered.to_csv('outputs/clustered_dataset.csv', index=False)


# --- MAIN INTERFACE TABS ---
tab_data, tab_eval, tab_visuals, tab_profiling, tab_marketing = st.tabs([
    "📂 Data Overview", 
    "📈 Model Evaluation", 
    "🎯 Visual Clusters", 
    "📊 Segment Profiling", 
    "💡 Marketing Playbook"
])

# --- TAB 1: DATA OVERVIEW ---
with tab_data:
    st.markdown('<div class="section-header">Raw Customer Data Insights</div>', unsafe_allow_html=True)
    
    # KPI cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{len(raw_df)}</div><div class="metric-label">Total Customers</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{raw_df["Age"].isna().sum() + raw_df["Annual_Income"].isna().sum() + raw_df["Spending_Score"].isna().sum()}</div><div class="metric-label">Anomalies/Nulls Imputed</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><div class="metric-value">${raw_df["Annual_Income"].mean():,.2f}</div><div class="metric-label">Avg Annual Income</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{raw_df["Spending_Score"].mean():.1f}</div><div class="metric-label">Avg Spending Score</div></div>', unsafe_allow_html=True)
        
    st.write("")
    
    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.subheader("Data Preview (Cleaned)")
        st.dataframe(df_cleaned.head(10), use_container_width=True)
    
    with col_right:
        st.subheader("Numeric Correlations")
        # Generate correlation plot
        fig, ax = plt.subplots(figsize=(6, 5))
        numeric_cols = df_cleaned.select_dtypes(include=[np.number])
        corr = numeric_cols.corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, cmap="coolwarm", annot=True, fmt=".2f", square=True, 
                    cbar=False, ax=ax, annot_kws={"size": 9})
        plt.title("Feature Correlations", fontsize=12, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

# --- TAB 2: MODEL EVALUATION ---
with tab_eval:
    st.markdown('<div class="section-header">Evaluating Optimal Cluster Count</div>', unsafe_allow_html=True)
    
    # Calculate elbow inertias and silhouette scores
    with st.spinner("Calculating optimization curves..."):
        k_vals, inertias = calculate_elbow(df_scaled, max_k=10)
        sil_scores = calculate_silhouette_scores(df_scaled, max_k=10)
    
    best_sil_k = max(sil_scores, key=sil_scores.get)
    st.success(f"💡 **Silhouette Score Suggestion**: Mathematical analysis indicates the best-separated cluster count is **K = {best_sil_k}** (score: **{sil_scores[best_sil_k]:.4f}**).")
    
    col_elb, col_sil = st.columns(2)
    with col_elb:
        st.subheader("Elbow Curve (Inertia)")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.plot(k_vals, inertias, marker='o', linestyle='-', color='#5E35B1', linewidth=2)
        ax.axvline(x=4, color='#D81B60', linestyle='--', label='Suggested Bend (K=4)')
        ax.set_xlabel('Number of Clusters (K)')
        ax.set_ylabel('Inertia (WCSS)')
        ax.set_title('Elbow Method', fontweight='bold')
        ax.legend()
        st.pyplot(fig)
        plt.close()
        
    with col_sil:
        st.subheader("Silhouette Score per K")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        k_sils = list(sil_scores.keys())
        scores = list(sil_scores.values())
        colors = ['#1E88E5' if k != selected_k else '#D81B60' for k in k_sils]
        ax.bar(k_sils, scores, color=colors, alpha=0.8)
        ax.set_xlabel('Number of Clusters (K)')
        ax.set_ylabel('Silhouette Score')
        ax.set_title('Silhouette Analysis (Higher is Better)', fontweight='bold')
        st.pyplot(fig)
        plt.close()

# --- TAB 3: VISUAL CLUSTERS ---
with tab_visuals:
    st.markdown('<div class="section-header">PCA Cluster Visualizations</div>', unsafe_allow_html=True)
    
    col_pca_plot, col_pca_info = st.columns([3, 1])
    with col_pca_plot:
        # Draw PCA scatter plot
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Color mapping palette
        palette = sns.color_palette("muted", selected_k)
        
        sns.scatterplot(
            x='PC1', y='PC2', hue='Cluster', data=df_pca,
            palette=palette, alpha=0.8, s=60, edgecolor='w', ax=ax
        )
        
        ax.set_title(f'Customer Clusters projected in PCA 2D Space (K = {selected_k})', fontweight='bold', pad=12)
        ax.set_xlabel('Principal Component 1')
        ax.set_ylabel('Principal Component 2')
        ax.legend(title='Cluster ID', bbox_to_anchor=(1.02, 1), loc='upper left')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
        
    with col_pca_info:
        st.subheader("Dimensionality Reduction Details")
        st.write("Since the processed dataset has **7 features**, it cannot be plotted directly. Principal Component Analysis (PCA) projects the variables into 2 orthogonal directions.")
        
        explained_var = pca.explained_variance_ratio_
        st.metric("PC1 Variance Captured", f"{explained_var[0]:.2%}")
        st.metric("PC2 Variance Captured", f"{explained_var[1]:.2%}")
        st.metric("Total Explained Variance", f"{sum(explained_var):.2%}")
        st.write("A total variance above 70% ensures that the 2D plot represents a high-fidelity rendering of customer distances.")

# --- TAB 4: SEGMENT PROFILING ---
with tab_profiling:
    st.markdown('<div class="section-header">Demographic & Behavioral Characteristics</div>', unsafe_allow_html=True)
    
    st.subheader("Summary Table")
    # Clean output formatting
    disp_summary = summary_stats.copy()
    disp_summary['Avg Age'] = disp_summary['Age'].map('{:.1f} yrs'.format)
    disp_summary['Avg Income'] = disp_summary['Annual_Income'].map('${:,.2f}'.format)
    disp_summary['Avg Spending Score'] = disp_summary['Spending_Score'].map('{:.1f}/100'.format)
    disp_summary['Avg Order Value'] = disp_summary['Average_Order_Value'].map('${:,.2f}'.format)
    disp_summary['Purchase Freq'] = disp_summary['Purchase_Frequency'].map('{:.1f} purchases/yr'.format)
    disp_summary['Recency'] = disp_summary['Last_Purchase_Days_Ago'].map('{:.1f} days'.format)
    disp_summary['Female %'] = disp_summary['Female_%'].map('{:.1f}%'.format)
    disp_summary['Share %'] = disp_summary['Percentage_of_Total'].map('{:.1f}%'.format)
    
    st.dataframe(disp_summary[['Segment_Name', 'Customer_Count', 'Share %', 'Avg Age', 'Female %', 'Avg Income', 'Avg Spending Score', 'Avg Order Value', 'Purchase Freq', 'Recency']], use_container_width=True)
    
    st.subheader("Feature Boxplots")
    
    feature_to_box = st.selectbox(
        "Select Feature to Compare Across Clusters:",
        ["Annual_Income", "Spending_Score", "Age", "Average_Order_Value", "Purchase_Frequency", "Last_Purchase_Days_Ago"]
    )
    
    fig, ax = plt.subplots(figsize=(10, 4.5))
    palette = sns.color_palette("muted", selected_k)
    sns.boxplot(x='Cluster', y=feature_to_box, data=df_clustered, palette=palette, hue='Cluster', legend=False, ax=ax)
    
    # Calculate and annotate means
    means = df_clustered.groupby('Cluster')[feature_to_box].mean()
    for cl, mean_val in means.items():
        label_text = f'Mean:\n${mean_val:.2f}' if 'Income' in feature_to_box or 'Order' in feature_to_box else f'Mean:\n{mean_val:.2f}'
        ax.text(cl, mean_val, label_text, ha='center', va='center', color='black', weight='bold',
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='gray', boxstyle='round,pad=0.2'))
                
    ax.set_title(f'Distribution of {feature_to_box.replace("_", " ")} by Cluster', fontweight='bold')
    ax.set_xlabel('Cluster ID')
    ax.set_ylabel(feature_to_box.replace("_", " "))
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# --- TAB 5: MARKETING PLAYBOOK ---
with tab_marketing:
    st.markdown('<div class="section-header">Tailored Marketing Interventions</div>', unsafe_allow_html=True)
    
    recommendations_db = {
        "VIP / Premium Loyalists": {
            "profile": "High income and highly active shoppers who spend heavily and buy frequently. They show high loyalty and quick return rates.",
            "icon": "💎",
            "strategies": [
                "Enroll in an exclusive Invite-Only VIP Rewards Program.",
                "Offer early access to new product launches and premium collections.",
                "Provide dedicated customer support and complimentary express shipping.",
                "Implement personal shopping assistants or bespoke curation services."
            ]
        },
        "Conservative Affluent": {
            "profile": "High income but conservative spending behavior. They buy less frequently but have a very high average order value when they do.",
            "icon": "💼",
            "strategies": [
                "Focus on value, durability, and high quality in marketing messaging.",
                "Offer high-threshold bundle deals (e.g., 'Save $100 when you spend $500').",
                "Promote warranty, security, and long-term utility of products.",
                "Send periodic re-engagement campaigns highlighting luxury/high-end items."
            ]
        },
        "Impulsive Spenders": {
            "profile": "Generally younger customers with lower incomes but exceptionally high spending scores. They purchase frequently but have smaller cart values.",
            "icon": "⚡",
            "strategies": [
                "Leverage flash sales, limited-time discount codes, and FOMO (Fear Of Missing Out).",
                "Promote low-barrier purchase options like 'Buy Now, Pay Later' (BNPL).",
                "Optimize social commerce channels (Instagram, TikTok) for quick, mobile checkout.",
                "Implement referral programs and user-generated content incentives."
            ]
        },
        "Mainstream Value Seekers": {
            "profile": "Average earners with moderate spending behaviors. They form a stable customer base that values deals and moderate prices.",
            "icon": "🛒",
            "strategies": [
                "Target with standard promotions, seasonal discounts, and buy-one-get-one (BOGO) offers.",
                "Promote standard loyalty programs where points translate directly to discounts.",
                "Cross-sell related products during the checkout sequence to raise average order value.",
                "Send reminder emails for abandoned carts and price drops on favorited items."
            ]
        }
    }
    
    # Loop over active clusters and match them to marketing entries
    cols = st.columns(min(selected_k, 4))
    
    # Sort summaries by Segment Name to map consistently
    sorted_summaries = summary_stats.sort_values(by='Segment_Name')
    
    for i, (idx, row) in enumerate(sorted_summaries.iterrows()):
        name = row['Segment_Name']
        rec = recommendations_db.get(name, {
            "profile": "Standard customer segment based on general demographics.",
            "icon": "👤",
            "strategies": ["Apply general marketing guidelines.", "A/B test different discount channels."]
        })
        
        # Place in appropriate column wrapper
        with cols[i % len(cols)]:
            st.markdown(f"### {rec['icon']} {name}")
            st.caption(f"**Cluster ID: {idx}** | Share: **{row['Percentage_of_Total']:.1f}%**")
            st.write(f"*{rec['profile']}*")
            st.markdown("**Action Playbook:**")
            for strat in rec['strategies']:
                st.markdown(f"- {strat}")

# --- DOWNLOAD ACTION ---
st.write("---")
st.subheader("📥 Export Labeled Customer Directory")
st.write("Download the complete customer directory with the assigned cluster tags for uploading to your CRM or Email marketing tools.")

# Convert df to csv bytes buffer
csv_buffer = io.StringIO()
df_clustered.to_csv(csv_buffer, index=False)
csv_bytes = csv_buffer.getvalue()

st.download_button(
    label="Download Clustered Dataset as CSV",
    data=csv_bytes,
    file_name="clustered_dataset.csv",
    mime="text/csv",
    key="download_csv"
)
