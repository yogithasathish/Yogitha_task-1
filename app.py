import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    layout="wide"
)

st.title("🛍️ Customer Segmentation Dashboard")

st.markdown(
    "Explore customer segments based on their demographics and purchasing behavior using K-Means clustering."
)

# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------

@st.cache_data
def get_data():

    df = pd.read_csv(
        "dataset/customer_data.csv",
        encoding='latin1'
    )

    # Create Age column
    if 'Year_Birth' in df.columns:
        df['Age'] = 2026 - df['Year_Birth']

    return df


# ---------------------------------------------------
# PREPROCESS + CLUSTER
# ---------------------------------------------------

def preprocess_and_cluster(df, selected_features, n_clusters):

    # Select features
    X = df[selected_features].copy()

    # Fill missing values
    X = X.fillna(X.mean())

    # Scale features
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    # KMeans
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    clusters = kmeans.fit_predict(X_scaled)

    # Add cluster labels
    df_clustered = df.copy()

    df_clustered['Cluster'] = clusters

    return df_clustered, kmeans, scaler

# ---------------------------------------------------
# LOAD DATA SAFELY
# ---------------------------------------------------

try:
    df = get_data()

except Exception as e:
    st.error(f"Could not load data: {e}")
    st.stop()

# ---------------------------------------------------
# SIDEBAR SETTINGS
# ---------------------------------------------------

st.sidebar.header("Segmentation Settings")

# Default features to cluster on
available_features = ['Income', 'Recency', 'MntWines', 'MntFruits', 'MntMeatProducts', 
                      'MntFishProducts', 'MntSweetProducts', 'MntGoldProds', 'Age', 
                      'NumWebPurchases', 'NumStorePurchases']
                      
selected_features = st.sidebar.multiselect(
    "Select Features for Clustering",
    available_features,
    default=['Income', 'MntWines', 'MntMeatProducts', 'Age']
)

n_clusters = st.sidebar.slider("Number of Clusters (k)", min_value=2, max_value=10, value=4)

if not selected_features:
    st.warning("Please select at least one feature for clustering.")
    st.stop()

# Run clustering
df_clustered, kmeans_model, scaler = preprocess_and_cluster(df, selected_features, n_clusters)

# Display Tabs
tab1, tab2, tab3 = st.tabs(["Data Overview", "Cluster Visualization", "Cluster Profiles"])

with tab1:
    st.subheader("Dataset Snapshot")
    st.dataframe(df.head(10))
    st.subheader("Descriptive Statistics")
    st.dataframe(df.describe())

with tab2:
    st.subheader("Interactive Cluster Visualization")
    
    if len(selected_features) >= 2:
        col1, col2 = st.columns(2)
        with col1:
            x_axis = st.selectbox("X-Axis", selected_features, index=0)
        with col2:
            y_axis = st.selectbox("Y-Axis", selected_features, index=1 if len(selected_features) > 1 else 0)
        
        fig = px.scatter(
            df_clustered, 
            x=x_axis, 
            y=y_axis, 
            color=df_clustered['Cluster'].astype(str),
            hover_data=['Income', 'Age'],
            title=f"Customer Segments: {x_axis} vs {y_axis}",
            color_discrete_sequence=px.colors.qualitative.Plotly
        )
        st.plotly_chart(fig, use_container_width=True)
        
        if len(selected_features) >= 3:
            st.subheader("3D Cluster Visualization")
            z_axis = st.selectbox("Z-Axis", selected_features, index=2)
            fig_3d = px.scatter_3d(
                df_clustered, 
                x=x_axis, 
                y=y_axis, 
                z=z_axis,
                color=df_clustered['Cluster'].astype(str),
                hover_data=['Income', 'Age'],
                title=f"3D View: {x_axis} vs {y_axis} vs {z_axis}",
                color_discrete_sequence=px.colors.qualitative.Plotly
            )
            st.plotly_chart(fig_3d, use_container_width=True)
    else:
        st.info("Select at least two features to view the scatter plot.")

with tab3:
    st.subheader("Cluster Profiles")
    st.markdown("This table shows the average values for the selected features within each cluster.")
    
    cluster_profiles = df_clustered.groupby('Cluster')[selected_features].mean().reset_index()
    st.dataframe(cluster_profiles.style.highlight_max(axis=0, color='lightgreen'))
    
    # Heatmap
    st.subheader("Cluster Heatmap")
    fig_heat, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(cluster_profiles.set_index('Cluster').T, annot=True, cmap="YlGnBu", fmt=".1f", ax=ax)
    st.pyplot(fig_heat)