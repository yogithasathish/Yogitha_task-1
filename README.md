# 🛍️ Customer Segmentation Dashboard

This project is an interactive Streamlit dashboard designed to explore customer segments based on their demographics and purchasing behavior using K-Means clustering.

## Features

- **Interactive Clustering**: Choose the features you want to cluster on (e.g., Income, Age, Amount spent on wines/meat, etc.) and select the number of clusters (k).
- **Data Overview**: View a snapshot of the raw data and descriptive statistics.
- **Visual Analysis**: 
  - Interactive 2D and 3D scatter plots of the customer segments.
  - Cluster profiles table highlighting average feature values for each segment.
  - Heatmap visualization of the cluster profiles.

## Setup & Installation

1. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

## Technologies Used
- **Streamlit**: For the interactive web dashboard.
- **Scikit-Learn**: For data preprocessing (`StandardScaler`) and clustering (`KMeans`).
- **Pandas**: For data manipulation.
- **Plotly & Seaborn**: For interactive and static visualizations.