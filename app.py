import os
import sys
import joblib
import numpy as np
import streamlit as st

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.recommender import recommend_products, find_matching_products


st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛒",
    layout="wide",
)


@st.cache_resource
def load_models():
    """
    Loads saved machine learning models only once.
    """

    kmeans = joblib.load("models/kmeans_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    segment_labels = joblib.load("models/segment_labels.pkl")
    similarity_df = joblib.load("models/product_similarity.pkl")

    return kmeans, scaler, segment_labels, similarity_df


def predict_customer_segment(recency, frequency, monetary, kmeans, scaler, segment_labels):
    """
    Predicts segment from user-entered RFM values.
    """

    input_data = np.array([[recency, frequency, monetary]])

    # Same transformation used while training
    input_log = np.log1p(input_data)

    # Same scaler used while training
    input_scaled = scaler.transform(input_log)

    cluster = kmeans.predict(input_scaled)[0]

    segment = segment_labels.get(cluster, "Unknown")

    return cluster, segment


def main():
    st.title("🛒 Shopper Spectrum")
    st.subheader("Customer Segmentation and Product Recommendation System")

    st.markdown(
        """
        This application helps an e-commerce business:
        - Recommend similar products using collaborative filtering
        - Segment customers using Recency, Frequency, and Monetary analysis
        """
    )

    try:
        kmeans, scaler, segment_labels, similarity_df = load_models()
    except FileNotFoundError:
        st.error("Model files not found.")
        st.info("Run this command first: python src/train_model.py")
        st.stop()

    tab1, tab2, tab3 = st.tabs(
        [
            "🎯 Product Recommendations",
            "👥 Customer Segmentation",
            "📊 Project Information",
        ]
    )

    # ---------------- Product Recommendation Tab ----------------
    with tab1:
        st.header("Product Recommendation Engine")

        st.write(
            "Enter a product name and get 5 similar products based on customer purchase behavior."
        )

        product_name = st.text_input(
            "Enter Product Name",
            placeholder="Example: WHITE HANGING HEART",
        )

        if st.button("Get Recommendations", key="recommend_button"):
            if product_name.strip() == "":
                st.warning("Please enter a product name.")

            else:
                matches = find_matching_products(product_name, similarity_df)

                if not matches:
                    st.error("Product not found. Try a different keyword.")

                    st.info("Example available products:")
                    sample_products = similarity_df.index[:10].tolist()

                    for product in sample_products:
                        st.write(f"• {product}")

                else:
                    selected_product, recommendations = recommend_products(
                        product_name,
                        similarity_df,
                        top_n=5,
                    )

                    st.success(f"Recommendations for: {selected_product}")

                    st.dataframe(
                        recommendations,
                        use_container_width=True,
                        hide_index=True,
                    )

                    st.caption(
                        "Similarity score closer to 1 means customers often purchased both products together."
                    )

    # ---------------- Customer Segmentation Tab ----------------
    with tab2:
        st.header("Customer Segmentation Predictor")

        st.write("Enter RFM values to predict the customer segment.")

        col1, col2, col3 = st.columns(3)

        with col1:
            recency = st.number_input(
                "Recency (days since last purchase)",
                min_value=0,
                value=30,
                step=1,
            )

        with col2:
            frequency = st.number_input(
                "Frequency (number of invoices)",
                min_value=1,
                value=5,
                step=1,
            )

        with col3:
            monetary = st.number_input(
                "Monetary (total amount spent)",
                min_value=0.0,
                value=1000.0,
                step=100.0,
            )

        if st.button("Predict Customer Segment", key="predict_button"):
            cluster, segment = predict_customer_segment(
                recency,
                frequency,
                monetary,
                kmeans,
                scaler,
                segment_labels,
            )

            st.success(f"Predicted Customer Segment: {segment}")

            if segment == "High-Value":
                st.info(
                    "This customer is recent, purchases frequently, and spends more. "
                    "Offer loyalty rewards, premium bundles, and early access."
                )

            elif segment == "Regular":
                st.info(
                    "This customer has stable purchasing behavior. "
                    "Use cross-selling and personalized discounts."
                )

            elif segment == "Occasional":
                st.info(
                    "This customer purchases less often. "
                    "Use reminders, seasonal offers, and small discounts."
                )

            elif segment == "At-Risk":
                st.warning(
                    "This customer has not purchased recently. "
                    "Use win-back campaigns, coupons, or retention emails."
                )

            st.caption(f"Internal KMeans Cluster ID: {cluster}")

    # ---------------- Information Tab ----------------
    with tab3:
        st.header("About the Project")

        st.markdown(
            """
            ### Machine Learning Methods Used

            **Customer Segmentation**
            - RFM Analysis
            - Log Transformation
            - StandardScaler
            - KMeans Clustering
            - Elbow Curve
            - Silhouette Score

            **Product Recommendation**
            - Item-Based Collaborative Filtering
            - Customer–Product Matrix
            - Cosine Similarity

            ### RFM Meaning

            | Metric | Meaning |
            |---|---|
            | Recency | Days since last purchase |
            | Frequency | Number of invoices/purchases |
            | Monetary | Total customer spend |
            """
        )

        st.image(
            "outputs/customer_clusters.png",
            caption="Customer Segmentation Visualization",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()