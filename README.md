# 🛒 SmartCart – E-commerce Customer Segmentation System

### Discovering Customer Behaviour Patterns Using Unsupervised Machine Learning

## 🌟 Project Overview

SmartCart is an E-commerce Customer Segmentation System developed to identify meaningful customer groups based on their demographics, purchasing behaviour, website engagement and loyalty-related indicators.

The project is based on a business problem where SmartCart, a growing e-commerce platform, has customer data but uses generic marketing and engagement strategies for all customers.

This makes it difficult to identify high-value customers, understand different purchasing patterns and recognize customers who may need better engagement.

To address this problem, I developed a customer segmentation approach using unsupervised machine learning techniques.

The main focus was not only to apply clustering algorithms but also to analyse the characteristics of each cluster and understand what makes different customer groups unique.

## 🎯 Problem Statement

SmartCart has collected data from 2,240 customers with 22 attributes covering:

- Customer demographics
- Purchase behaviour
- Website activity
- Customer feedback
- Marketing campaign response

However, the platform lacks a clear understanding of different customer behaviour patterns.

The objective is to group customers into meaningful segments using clustering algorithms and generate insights that can support personalized marketing strategies and customer retention.

## 🎯 Project Objectives

- Identify different customer segments based on purchasing behaviour.
- Understand customer income and spending patterns.
- Analyse customer engagement across website, catalogue and physical stores.
- Discover hidden patterns in customer data.
- Apply dimensionality reduction to simplify the dataset.
- Implement and explore different clustering algorithms.
- Interpret cluster characteristics using statistical analysis.
- Generate meaningful insights for data-driven marketing decisions.

## 📂 Dataset Description

The dataset contains:

- **Total Customer Records:** 2,240
- **Total Original Attributes:** 22

### 1. Customer Demographics

| Feature | Description |
|---|---|
| ID | Unique customer identifier |
| Year_Birth | Customer birth year |
| Education | Highest education level |
| Marital_Status | Customer marital status |
| Income | Yearly household income |
| Kidhome | Number of small children |
| Teenhome | Number of teenagers |
| Dt_Customer | Customer enrollment date |

### 2. Purchase Behaviour – Amount Spent

| Feature | Description |
|---|---|
| MntWines | Spending on wine products |
| MntFruits | Spending on fruits |
| MntMeatProducts | Spending on meat products |
| MntFishProducts | Spending on fish products |
| MntSweetProducts | Spending on sweet products |
| MntGoldProds | Spending on gold products |

### 3. Purchase Behaviour – Frequency

| Feature | Description |
|---|---|
| NumDealsPurchases | Purchases using discounts |
| NumWebPurchases | Purchases through website |
| NumCatalogPurchases | Purchases through catalogue |
| NumStorePurchases | Purchases through physical stores |
| NumWebVisitsMonth | Website visits per month |

### 4. Customer Feedback and Engagement

| Feature | Description |
|---|---|
| Recency | Days since the last purchase |
| Complain | Whether the customer complained in the last two years |
| Response | Response to the marketing campaign |

## ⚙️ Project Workflow

### 1. Data Loading and Exploration

- Imported the dataset using Pandas.
- Examined the first few records.
- Checked dataset dimensions and data types.
- Identified missing values.
- Explored the distribution of different customer attributes.

### 2. Data Cleaning and Missing Value Treatment

Identified missing values in the Income column.

Applied median imputation to handle missing income values.

```python
df["Income"] = df["Income"].fillna(df["Income"].median())
```

This helped preserve customer records instead of dropping rows with missing values.

### 3. Feature Engineering

Created additional features to make customer behaviour analysis more meaningful.

**Age**

Calculated customer age using the birth year.

```python
df["Age"] = 2026 - df["Year_Birth"]
```

**Customer Tenure**

Converted the enrollment date into datetime format and calculated the number of days between the latest enrollment date in the dataset and each customer's enrollment date.

```python
df["Dt_Customer"] = pd.to_datetime(
    df["Dt_Customer"], dayfirst=True
)

ref_date = df["Dt_Customer"].max()

df["customer_tuner_days"] = (
    ref_date - df["Dt_Customer"]
).dt.days
```

**Total Spending**

Combined spending across six product categories:

- Wines
- Fruits
- Meat products
- Fish products
- Sweet products
- Gold products

**Total Children**

Combined the number of children and teenagers in the household.

**Education Grouping**

Grouped education categories into three meaningful groups:

- UnderGraduate
- Graduate
- PostGraduate

**Living With**

Grouped marital status into:

- Together
- Alone

This helped simplify categorical information for further analysis.

### 4. Feature Selection and Column Removal

Removed columns that were no longer required after feature engineering.

These included:

- ID
- Year_Birth
- Marital_Status
- Kidhome
- Teenhome
- Dt_Customer
- Individual product spending columns

The original spending columns were replaced by the newly created Total Spending feature.

### 5. Outlier Detection and Treatment

Used pair plots to visually examine the distributions and relationships of important numerical features.

Applied filtering to remove extreme values:

- Age greater than or equal to 90.
- Income greater than or equal to 600,000.

The dataset was reduced from 2,240 to 2,236 records after this filtering.

### 6. Correlation Analysis

Created a correlation matrix and heatmap to understand relationships among numerical features.

This helped explore how different customer attributes relate to one another, including income, spending, purchasing frequency and campaign response.

### 7. Categorical Encoding

Applied OneHotEncoder to convert categorical features into numerical representations.

Encoded features:

- Education
- living_with

This allowed categorical information to be included in the clustering workflow.

### 8. Feature Scaling

Applied StandardScaler to standardize the numerical features.

Scaling was important because customer income, spending and purchasing frequency have different numerical ranges.

Standardization ensured that features with larger values did not dominate the distance-based clustering process simply because of their scale.

### 9. Dimensionality Reduction – PCA

Applied Principal Component Analysis (PCA) to reduce the dimensionality of the scaled dataset.

Used three principal components for visualization and clustering.

**Explained Variance Ratio:**

- PCA 1: 23.16%
- PCA 2: 11.39%
- PCA 3: 10.41%

**Total Variance Explained: Approximately 44.95%**

PCA helped transform the high-dimensional customer dataset into a three-dimensional representation, making it easier to visualize and analyse customer groups.

### 10. Finding the Optimal Number of Clusters

Used two evaluation techniques to explore the appropriate number of clusters.

**Elbow Method**

- Calculated Within-Cluster Sum of Squares (WCSS).
- Evaluated different values of K.
- Used KneeLocator to identify the elbow point.
- Identified four clusters as the elbow point.

**Silhouette Score**

- Calculated silhouette scores for different cluster counts.
- Used the scores to evaluate how well customers were separated into clusters.
- Visualized the scores to understand clustering quality.

Based on the Elbow Method, selected **K = 4** for the clustering implementations.

### 11. Clustering Algorithms

Implemented two unsupervised machine learning algorithms.

**K-Means Clustering**

- Implemented K-Means with four clusters.
- Used PCA-transformed features.
- Visualized customer groups using a 3D scatter plot.

**Agglomerative Clustering**

- Implemented Agglomerative Clustering with four clusters.
- Used Ward linkage.
- Generated cluster labels for further analysis.

Both algorithms were explored to understand different approaches to customer grouping.

### 12. Cluster Characterization and Analysis

This was one of the most important learning parts of the project.

After applying Agglomerative Clustering, calculated the mean values of different features for each cluster.

Instead of stopping after assigning cluster labels, analysed:

- Average customer income
- Total spending
- Website visits
- Website purchases
- Catalogue purchases
- Store purchases
- Marketing campaign response
- Age
- Customer tenure
- Number of children
- Education
- Living arrangements

This helped convert numerical cluster labels into meaningful customer behaviour insights.

## 📊 Cluster Analysis and Insights

The final cluster characterization uses the labels generated by Agglomerative Clustering.

The following colour mapping was used in visualizations:

- 🔴 Cluster 0 – Red
- 🔵 Cluster 1 – Blue
- 🟡 Cluster 2 – Yellow
- 🟢 Cluster 3 – Green

### 🔴 Cluster 0 – Lower-Income, Lower-Spending Customers

**Average Income:** 39,680.58  
**Average Total Spending:** 221.96

Characteristics:

- Relatively lower income.
- Lower overall spending.
- Average website visits: 6.31 per month.
- Average website purchases: 3.15.
- Average catalogue purchases: 0.97.
- Average store purchases: 4.14.
- Customers generally living together.
- Average campaign response: 7.62%.

**Business Insight:**

This group represents relatively lower-spending customers with frequent website visits compared with the higher-spending groups. Relevant product recommendations and engagement campaigns could help improve their shopping activity.

### 🔵 Cluster 1 – Higher-Income, Higher-Spending Customers

**Average Income:** 72,808.45  
**Average Total Spending:** 1,236.59

Characteristics:

- Relatively higher income.
- Highest average total spending among the four clusters.
- Average website visits: 3.58 per month.
- Average website purchases: 5.69.
- Average catalogue purchases: 5.50.
- Average store purchases: 8.66.
- Customers generally living together.
- Average campaign response: 16.67%.

**Business Insight:**

This group represents high-income customers with strong purchasing activity across website, catalogue and physical store channels. They can be considered an important customer segment for targeted engagement and retention strategies.

### 🟡 Cluster 2 – Lower-Income, Lower-Spending Customers

**Average Income:** 36,960.14  
**Average Total Spending:** 165.70

Characteristics:

- Relatively lower income.
- Lowest average total spending among the four clusters.
- Average website visits: 6.66 per month.
- Average website purchases: 2.71.
- Average catalogue purchases: 0.84.
- Average store purchases: 3.62.
- Customers generally living alone.
- Average campaign response: 14.19%.

**Business Insight:**

This group has relatively low purchasing activity despite having the highest average website visits. This indicates a difference between browsing activity and actual purchasing behaviour.

Understanding this gap could help the business improve customer engagement and conversion strategies.

### 🟢 Cluster 3 – Higher-Income, Higher-Spending Customers

**Average Income:** 70,722.68  
**Average Total Spending:** 1,190.39

Characteristics:

- Relatively higher income.
- High overall spending.
- Average website visits: 3.73 per month.
- Average website purchases: 5.79.
- Average catalogue purchases: 5.01.
- Average store purchases: 8.43.
- Customers generally living alone.
- Highest average campaign response: 32.01%.

**Business Insight:**

This group represents high-income and high-spending customers with active purchasing behaviour across multiple channels.

It also has the highest average campaign response, making it an interesting segment for personalized marketing and customer retention strategies.

### 🔍 Important Observation

Clusters 0 and 2 have relatively similar income and spending levels. However, they differ in customer living arrangements and some purchasing patterns.

Similarly, Clusters 1 and 3 have relatively high income and spending, but differ in demographic characteristics and campaign response.

This demonstrates why analysing cluster properties is important instead of interpreting clusters only through their numerical labels.

## 📌 Key Project Visualizations

The project includes visualizations for:

- Pair plots for exploring numerical feature distributions.
- Correlation heatmap.
- PCA-based 3D customer representation.
- Elbow Method curve.
- Silhouette Score curve.
- K-Means clustering visualization.
- Agglomerative Clustering visualization.
- Cluster distribution count plot.
- Income vs Total Spending scatter plot.
- Cluster-wise statistical summary.

## 💡 Key Learnings

Through this project, I gained practical experience in:

- Exploring and understanding real-world customer datasets.
- Handling missing values and outliers.
- Performing feature engineering.
- Understanding categorical encoding.
- Learning the importance of feature scaling.
- Applying PCA for dimensionality reduction.
- Understanding K-Means and Agglomerative Clustering.
- Using the Elbow Method and Silhouette Score.
- Analysing cluster properties using group-wise mean values.
- Comparing customer segments based on income, spending and purchasing behaviour.
- Converting clustering results into meaningful business insights.

**My biggest learning:** Clustering is not just about grouping similar data points. The real value comes from analysing the characteristics of each cluster and understanding the patterns hidden within the data.

## 🛠️ Technologies and Libraries Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- PCA
- K-Means Clustering
- Agglomerative Clustering
- StandardScaler
- OneHotEncoder
- KneeLocator

## 🎯 Project Outcome

Successfully developed a customer segmentation workflow that identified four distinct customer groups using unsupervised machine learning.

The analysis revealed meaningful differences in customer income, spending behaviour, purchasing channels, website engagement, demographic characteristics and campaign response.

These findings demonstrate how customer segmentation can help businesses understand their customers better and support more informed marketing and customer engagement decisions.

## 🚀 Conclusion

SmartCart helped me understand the complete workflow of an unsupervised machine learning project, starting from data preprocessing and feature engineering to dimensionality reduction, clustering and cluster characterization.

The most valuable part of this project was learning how to interpret clusters beyond their numerical labels and translate statistical analysis into meaningful customer behaviour insights.
