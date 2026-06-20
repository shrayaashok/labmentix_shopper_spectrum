import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def create_product_similarity(df):
    """
    Creates item-based collaborative filtering similarity matrix.
    """

    customer_product_matrix = pd.pivot_table(
        df,
        index="CustomerID",
        columns="Description",
        values="Quantity",
        aggfunc="sum",
        fill_value=0,
    )

    # Products become rows
    product_customer_matrix = customer_product_matrix.T

    similarity_matrix = cosine_similarity(product_customer_matrix)

    similarity_df = pd.DataFrame(
        similarity_matrix,
        index=product_customer_matrix.index,
        columns=product_customer_matrix.index,
    )

    return similarity_df


def find_matching_products(product_name, similarity_df, limit=10):
    """
    Returns product names that partially match user input.
    """

    product_name = product_name.upper().strip()

    matches = [
        product
        for product in similarity_df.index
        if product_name in product.upper()
    ]

    return matches[:limit]


def recommend_products(product_name, similarity_df, top_n=5):
    """
    Returns top N similar products.
    """

    matches = find_matching_products(product_name, similarity_df)

    if len(matches) == 0:
        return None, []

    selected_product = matches[0]

    recommendations = (
        similarity_df[selected_product]
        .sort_values(ascending=False)
        .drop(selected_product, errors="ignore")
        .head(top_n)
        .reset_index()
    )

    recommendations.columns = ["Product", "Similarity Score"]

    return selected_product, recommendations