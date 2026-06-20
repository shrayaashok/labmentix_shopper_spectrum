import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import load_and_clean_data, create_rfm
from src.recommender import create_product_similarity


DATA_PATH = "data/online_retail.csv"
MODEL_DIR = "models"
OUTPUT_DIR = "outputs"


def create_folders():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_eda_charts(df, rfm):
    """
    Saves all EDA plots.
    """

    sns.set_theme(style="whitegrid")

    # Top countries by revenue
    country_sales = (
        df.groupby("Country")["TotalAmount"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    plt.figure(figsize=(12, 6))
    sns.barplot(x=country_sales.values, y=country_sales.index)
    plt.title("Top 10 Countries by Revenue")
    plt.xlabel("Revenue")
    plt.ylabel("Country")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/top_countries.png")
    plt.close()

    # Top products by quantity
    top_products = (
        df.groupby("Description")["Quantity"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )

    plt.figure(figsize=(12, 6))
    sns.barplot(x=top_products.values, y=top_products.index)
    plt.title("Top 10 Selling Products")
    plt.xlabel("Quantity Sold")
    plt.ylabel("Product")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/top_products.png")
    plt.close()

    # Monthly revenue trend
    monthly_sales = (
        df.set_index("InvoiceDate")
        .resample("ME")["TotalAmount"]
        .sum()
    )

    plt.figure(figsize=(12, 6))
    plt.plot(monthly_sales.index, monthly_sales.values, marker="o")
    plt.title("Monthly Revenue Trend")
    plt.xlabel("Month")
    plt.ylabel("Revenue")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/monthly_sales.png")
    plt.close()

    # RFM monetary distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(rfm["Monetary"], bins=50, kde=True)
    plt.title("Customer Monetary Distribution")
    plt.xlabel("Total Customer Spend")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/monetary_distribution.png")
    plt.close()


def find_best_k(rfm_scaled):
    """
    Calculates inertia and silhouette score for K values 2 to 8.
    """

    k_values = range(2, 9)
    inertia_values = []
    silhouette_values = []

    for k in k_values:
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10,
        )

        labels = model.fit_predict(rfm_scaled)

        inertia_values.append(model.inertia_)
        silhouette_values.append(silhouette_score(rfm_scaled, labels))

    # Elbow graph
    plt.figure(figsize=(8, 5))
    plt.plot(list(k_values), inertia_values, marker="o")
    plt.title("Elbow Curve for KMeans")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Inertia")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/elbow_curve.png")
    plt.close()

    # Silhouette graph
    plt.figure(figsize=(8, 5))
    plt.plot(list(k_values), silhouette_values, marker="o")
    plt.title("Silhouette Score by Cluster Count")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Silhouette Score")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/silhouette_scores.png")
    plt.close()

    best_k = list(k_values)[np.argmax(silhouette_values)]

    print("\nKMeans Evaluation:")
    for k, inertia, score in zip(k_values, inertia_values, silhouette_values):
        print(f"K={k} | Inertia={inertia:.2f} | Silhouette={score:.4f}")

    print(f"\nBest K based on silhouette score: {best_k}")

    return best_k


def assign_segment_labels(cluster_profile):
    """
    Assigns business labels based on relative RFM behavior.
    Lower recency is better.
    Higher frequency and monetary are better.
    """

    profile = cluster_profile.copy()

    # Score each cluster using rankings
    profile["RecencyRank"] = profile["Recency"].rank(ascending=True)
    profile["FrequencyRank"] = profile["Frequency"].rank(ascending=False)
    profile["MonetaryRank"] = profile["Monetary"].rank(ascending=False)

    profile["ValueScore"] = (
        profile["RecencyRank"]
        + profile["FrequencyRank"]
        + profile["MonetaryRank"]
    )

    ordered_clusters = profile.sort_values("ValueScore").index.tolist()

    labels = {}

    if len(ordered_clusters) >= 4:
        labels[ordered_clusters[0]] = "High-Value"
        labels[ordered_clusters[1]] = "Regular"
        labels[ordered_clusters[-2]] = "Occasional"
        labels[ordered_clusters[-1]] = "At-Risk"

        for cluster in ordered_clusters[2:-2]:
            labels[cluster] = "Potential Loyalist"

    else:
        for index, cluster in enumerate(ordered_clusters):
            if index == 0:
                labels[cluster] = "High-Value"
            elif index == len(ordered_clusters) - 1:
                labels[cluster] = "At-Risk"
            else:
                labels[cluster] = "Regular"

    return labels


def train_customer_segmentation(rfm):
    """
    Trains KMeans using log-transformed RFM.
    """

    rfm_features = rfm[["Recency", "Frequency", "Monetary"]].copy()

    # Log transformation handles highly skewed monetary values
    rfm_log = np.log1p(rfm_features)

    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm_log)

    best_k = find_best_k(rfm_scaled)

    # You may force 4 clusters if your project rubric requires exactly 4:
    # best_k = 4

    kmeans = KMeans(
        n_clusters=best_k,
        random_state=42,
        n_init=10,
    )

    rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

    cluster_profile = (
        rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]]
        .mean()
        .round(2)
    )

    segment_labels = assign_segment_labels(cluster_profile)

    rfm["Segment"] = rfm["Cluster"].map(segment_labels)

    print("\nCluster Profiles:")
    print(cluster_profile)

    print("\nCluster Labels:")
    print(segment_labels)

    # Scatter plot
    plt.figure(figsize=(12, 7))
    sns.scatterplot(
        data=rfm,
        x="Frequency",
        y="Monetary",
        hue="Segment",
        palette="Set2",
        s=80,
    )
    plt.title("Customer Segments: Frequency vs Monetary")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/customer_clusters.png")
    plt.close()

    return kmeans, scaler, segment_labels, rfm, cluster_profile


def main():
    create_folders()

    print("Loading and cleaning dataset...")
    df = load_and_clean_data(DATA_PATH)

    print(f"Cleaned dataset shape: {df.shape}")

    # Save cleaned data
    df.to_csv("data/cleaned_online_retail.csv", index=False)

    print("Creating RFM table...")
    rfm = create_rfm(df)

    print("Creating EDA charts...")
    save_eda_charts(df, rfm)

    print("Training customer segmentation model...")
    kmeans, scaler, segment_labels, rfm, cluster_profile = train_customer_segmentation(rfm)

    print("Creating recommendation similarity matrix...")
    similarity_df = create_product_similarity(df)

    # Save artifacts
    joblib.dump(kmeans, f"{MODEL_DIR}/kmeans_model.pkl")
    joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")
    joblib.dump(segment_labels, f"{MODEL_DIR}/segment_labels.pkl")
    joblib.dump(similarity_df, f"{MODEL_DIR}/product_similarity.pkl")

    rfm.to_csv(f"{MODEL_DIR}/customer_segments.csv", index=False)
    cluster_profile.to_csv(f"{MODEL_DIR}/cluster_profiles.csv")

    print("\nTraining completed successfully.")
    print("Models saved inside models/ folder.")
    print("Charts saved inside outputs/ folder.")


if __name__ == "__main__":
    main()