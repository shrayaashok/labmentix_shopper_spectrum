import pandas as pd


def load_and_clean_data(file_path):
    """
    Loads the retail dataset and performs cleaning.
    """

    try:
        df = pd.read_csv(file_path, encoding="ISO-8859-1")
    except UnicodeDecodeError:
        df = pd.read_csv(file_path, encoding="utf-8")

    df.columns = df.columns.str.strip()

    # Convert invoice date
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")

    # Remove rows where important values are missing
    df = df.dropna(
        subset=[
            "InvoiceNo",
            "StockCode",
            "Description",
            "Quantity",
            "InvoiceDate",
            "UnitPrice",
            "CustomerID",
        ]
    )

    # Customer ID should be integer
    df["CustomerID"] = df["CustomerID"].astype(int)

    # Remove cancelled invoices
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]

    # Keep only valid purchase values
    df = df[df["Quantity"] > 0]
    df = df[df["UnitPrice"] > 0]

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Product description cleanup
    df["Description"] = df["Description"].astype(str).str.strip().str.upper()

    # Remove empty descriptions
    df = df[df["Description"] != ""]

    # Total amount for each row
    df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]

    return df


def create_rfm(df):
    """
    Creates Recency, Frequency, Monetary table.
    """

    snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalAmount", "sum"),
    )

    rfm = rfm.reset_index()

    return rfm