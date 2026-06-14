# Customer Segmentation Analysis Report

## Executive Summary
This report outlines the customer segmentation analysis conducted using a K-Means clustering algorithm on synthetic e-commerce data (1000 customers). The pipeline automatically cleaned the dataset, imputed missing features, normalized variables, and mapped customer personas to support personalized marketing initiatives.

## Identified Customer Segments

| Segment ID | Persona Name | Count | Share (%) | Avg Age | Female % | Avg Income ($) | Avg Spending Score (1-100) | Avg Purchase Freq | Avg Order Value ($) | Avg Recency (Days) |
|---|---|---|---|---|---|---|---|---|---|---|
| **2** | **Conservative Affluent** | 247 | 24.7% | 52.2 | 49.8% | $110,227.60 | 24.4 | 9.5 | $250.23 | 90.8 |
| **3** | **Impulsive Spenders** | 267 | 26.7% | 23.8 | 62.9% | $33,534.63 | 77.7 | 20.5 | $68.01 | 20.8 |
| **1** | **Mainstream Value Seekers** | 236 | 23.6% | 42.9 | 46.2% | $60,183.83 | 48.4 | 15.1 | $120.91 | 44.3 |
| **0** | **VIP / Premium Loyalists** | 250 | 25.0% | 37.8 | 54.8% | $104,783.99 | 84.6 | 31.3 | $321.56 | 14.5 |


## Detailed Persona Profiles & Marketing Recommendations

### Segment 2: Conservative Affluent
**Profile Description:** High income but conservative spending behavior. They buy less frequently but have a very high average order value when they do.

**Strategic Actions:**
- Focus on value, durability, and high quality in marketing messaging.
- Offer high-threshold bundle deals (e.g., 'Save $100 when you spend $500').
- Promote warranty, security, and long-term utility of products.
- Send periodic re-engagement campaigns highlighting luxury/high-end items.


### Segment 3: Impulsive Spenders
**Profile Description:** Generally younger customers with lower incomes but exceptionally high spending scores. They purchase frequently but have smaller cart values.

**Strategic Actions:**
- Leverage flash sales, limited-time discount codes, and FOMO (Fear Of Missing Out).
- Promote low-barrier purchase options like 'Buy Now, Pay Later' (BNPL).
- Optimize social commerce channels (Instagram, TikTok) for quick, mobile checkout.
- Implement referral programs and user-generated content incentives.


### Segment 1: Mainstream Value Seekers
**Profile Description:** Average earners with moderate spending behaviors. They form a stable customer base that values deals and moderate prices.

**Strategic Actions:**
- Target with standard promotions, seasonal discounts, and buy-one-get-one (BOGO) offers.
- Promote standard loyalty programs where points translate directly to discounts.
- Cross-sell related products during the checkout sequence to raise average order value.
- Send reminder emails for abandoned carts and price drops on favorited items.


### Segment 0: VIP / Premium Loyalists
**Profile Description:** High income and highly active shoppers who spend heavily and buy frequently. They show high loyalty and quick return rates.

**Strategic Actions:**
- Enroll in an exclusive Invite-Only VIP Rewards Program.
- Offer early access to new product launches and premium collections.
- Provide dedicated customer support and complimentary express shipping.
- Implement personal shopping assistants or bespoke curation services.


## Model Evaluation Insights
- **Elbow Curve:** The inflection point indicates that 4 clusters capture the variance efficiently while avoiding overfitting.
- **Silhouette Analysis:** Highlights solid group cohesion with clean separation between high-income and low-income categories.
- **Principal Component Analysis (PCA):** Reduces dimensionality to 2D showing distinct, non-overlapping boundary divisions for the four main customer behaviors.