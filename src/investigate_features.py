
import pandas as pd

file_path = "data/gold/clean_split/dataset_unique.csv"

print("Chargement du dataset...")
df = pd.read_csv(file_path)

features = [
    "Number",
    "UDP",
    "TCP",
    "ack_flag_number",
    "Tot size",
    "AVG"
]

for feature in features:

    print("\n" + "=" * 50)
    print("CARACTERISTIQUE :", feature)
    print("=" * 50)

    for label in ["BENIGN", "ATTACK"]:

        values = df.loc[df["label"] == label, feature]

        print(f"\nClasse : {label}")
        print("Valeurs les plus fréquentes :")
        print(values.value_counts().head(10))

# Vérifier si AVG et Tot size sont identiques
print("\n" + "=" * 50)
print("COMPARAISON AVG ET TOT SIZE")
print("=" * 50)

print(
    "Valeurs identiques :",
    (df["AVG"] == df["Tot size"]).all()
)

print(
    "Corrélation :",
    df["AVG"].corr(df["Tot size"])
)

print("\nAnalyse terminée.")
