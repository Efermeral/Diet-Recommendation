import pandas as pd

def normalize_data(df, selected_features):
    X_scaled = []

    for _, row in df[selected_features].iterrows():
        normalized_row = []

        for col in selected_features:
            value = float(row[col])

            min_val = float(df[col].min())
            max_val = float(df[col].max())

            if max_val == min_val:
                normalized_value = 0
            else:
                normalized_value = (value - min_val) / (max_val - min_val)

            normalized_row.append(normalized_value)

        X_scaled.append(normalized_row)

    df_norm = pd.DataFrame(X_scaled, columns=selected_features)
    df_norm.insert(0, df.columns[0], df.iloc[:, 0])

    return df_norm, X_scaled