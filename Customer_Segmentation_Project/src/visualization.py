import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set premium aesthetic styles
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['font.family'] = 'sans-serif'

def plot_elbow_curve(k_values, inertias, output_path='outputs'):
    """Plots and saves the elbow curve."""
    os.makedirs(output_path, exist_ok=True)
    plt.figure(figsize=(8, 5))
    
    # Plotting line and markers with a sleek violet color
    plt.plot(k_values, inertias, marker='o', linestyle='-', color='#5E35B1', linewidth=2.5, markersize=8)
    
    plt.title('Elbow Curve for Optimal K Selection', pad=15, fontweight='bold')
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('Within-Cluster Sum of Squares (Inertia)')
    plt.xticks(k_values)
    
    # Adding annotation to highlight the optimal bend (usually K=4)
    # We look for K=4 as a standard inflection point
    if 4 in k_values:
        idx = k_values.index(4)
        plt.annotate('Elbow Point (K=4)', 
                     xy=(4, inertias[idx]), 
                     xytext=(5, inertias[idx] + (max(inertias)-min(inertias))*0.15),
                     arrowprops=dict(facecolor='#D81B60', shrink=0.08, width=1.5, headwidth=8),
                     fontweight='bold', color='#D81B60')
                     
    plt.tight_layout()
    file_path = os.path.join(output_path, 'elbow_curve.png')
    plt.savefig(file_path, dpi=300)
    plt.close()
    print(f"Elbow curve saved to: {file_path}")

def plot_correlation_heatmap(df, output_path='outputs'):
    """Plots and saves a correlation heatmap for numeric features."""
    os.makedirs(output_path, exist_ok=True)
    plt.figure(figsize=(9, 7))
    
    # Select only numeric columns (excluding IDs or categorical)
    numeric_df = df.select_dtypes(include=[np.number])
    
    corr_matrix = numeric_df.corr()
    
    # Mask to show only the lower triangle
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    # Custom colormap: Coolwarm/Icefire theme
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    
    sns.heatmap(corr_matrix, mask=mask, cmap=cmap, vmax=1.0, vmin=-1.0, center=0,
                annot=True, fmt=".2f", square=True, linewidths=.5, 
                cbar_kws={"shrink": .75}, annot_kws={"size": 10})
                
    plt.title('Feature Correlation Heatmap', pad=20, fontweight='bold')
    plt.tight_layout()
    
    file_path = os.path.join(output_path, 'correlation_heatmap.png')
    plt.savefig(file_path, dpi=300)
    plt.close()
    print(f"Correlation heatmap saved to: {file_path}")

def plot_pca_clusters(df_pca, labels, output_path='outputs'):
    """Plots and saves the 2D PCA cluster visualization."""
    os.makedirs(output_path, exist_ok=True)
    plt.figure(figsize=(9, 7))
    
    # Add labels to the PCA dataframe
    plot_df = df_pca.copy()
    plot_df['Cluster'] = [f'Segment {l}' for l in labels]
    
    # Sophisticated custom palette
    palette = {
        'Segment 0': '#1E88E5',  # Blue
        'Segment 1': '#D81B60',  # Red-Pink
        'Segment 2': '#FFB300',  # Yellow-Gold
        'Segment 3': '#43A047'   # Green
    }
    
    # Make sure we cover all unique segments present in labels
    unique_labels = sorted(list(set(labels)))
    current_palette = {f'Segment {l}': palette.get(f'Segment {l}', sns.color_palette()[l]) for l in unique_labels}
    
    sns.scatterplot(
        x='PC1', y='PC2', hue='Cluster', data=plot_df,
        palette=current_palette, alpha=0.8, s=70, edgecolor='w', linewidth=0.5
    )
    
    plt.title('Customer Segments Visualized via PCA (2D)', pad=15, fontweight='bold')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.legend(title='Customer Segments', bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    file_path = os.path.join(output_path, 'pca_clusters.png')
    plt.savefig(file_path, dpi=300)
    plt.close()
    print(f"PCA cluster plot saved to: {file_path}")

def plot_segment_analysis(df_with_labels, output_path='outputs'):
    """Plots and saves a grid of comparisons showing segment characteristics."""
    os.makedirs(output_path, exist_ok=True)
    
    # Set up a 2x2 grid of boxplots for key features
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    features_to_plot = [
        ('Annual_Income', 'Annual Income ($)'),
        ('Spending_Score', 'Spending Score (1-100)'),
        ('Age', 'Age'),
        ('Average_Order_Value', 'Average Order Value ($)')
    ]
    
    # Sophisticated custom palette
    palette = {
        0: '#1E88E5',  # Segment 0
        1: '#D81B60',  # Segment 1
        2: '#FFB300',  # Segment 2
        3: '#43A047'   # Segment 3
    }
    
    for i, (col, label) in enumerate(features_to_plot):
        row_idx = i // 2
        col_idx = i % 2
        ax = axes[row_idx, col_idx]
        
        sns.boxplot(
            x='Cluster', y=col, data=df_with_labels, 
            ax=ax, palette=palette, hue='Cluster', legend=False
        )
        
        ax.set_title(f'{label} Distribution by Segment', fontweight='bold', pad=10)
        ax.set_xlabel('Customer Segment')
        ax.set_ylabel(label)
        
        # Calculate mean for each cluster and annotate
        means = df_with_labels.groupby('Cluster')[col].mean()
        for cl, mean_val in means.items():
            ax.text(cl, mean_val, f'Mean:\n${mean_val:.1f}' if 'Income' in label or 'Order' in label else f'Mean:\n{mean_val:.1f}', 
                    ha='center', va='center', color='black', weight='bold',
                    bbox=dict(facecolor='white', alpha=0.7, edgecolor='gray', boxstyle='round,pad=0.2'))

    plt.suptitle('Behavioral & Demographic Features across Customer Segments', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    file_path = os.path.join(output_path, 'segment_features.png')
    plt.savefig(file_path, dpi=300)
    plt.close()
    print(f"Segment characterization plot saved to: {file_path}")
