
import pandas as pd

file_path = "data/gold/clean_split/train.csv"

print("Chargement des données...")
df = pd.read_csv(file_path)

top_features = [
    "UDP",
    "TCP",
    "Number",
    "Header_Length",
    "ack_flag_number",
    "Tot size",
    "AVG"
]

print("\n========== ANALYSE PAR CLASSE ==========")

for feature in top_features:

    print(f"\n===== {feature} =====")

    result = df.groupby("label")[feature].agg(
        ["mean", "median", "std", "min", "max"]
    )

    print(result)

print("\nAnalyse terminée.")
