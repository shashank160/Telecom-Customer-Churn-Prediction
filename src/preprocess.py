import pandas as pd


def load_data(path):
    return pd.read_csv(path)


def clean_data(df):
    # Remove customer ID: Assign the result back to df
    df = df.drop("customerID", axis=1)

    # Convert TotalCharges
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    # Fill missing values: Assign the result back to the specific column
    df["TotalCharges"] = df["TotalCharges"].fillna(
        df["TotalCharges"].median()
    )

    return df


def encode_features(df):

    df = pd.get_dummies(
        df,
        drop_first=True
    )

    return df


def main():

    df = load_data(
        "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    )

    df = clean_data(df)

    df = encode_features(df)

    df.to_csv(
        "data/processed/churn_processed.csv",
        index=False
    )

    print("Processed dataset saved.")


if __name__ == "__main__":
    main()