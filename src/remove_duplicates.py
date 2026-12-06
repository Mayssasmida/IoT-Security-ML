
import pandas as pd
import os

input_path = "data/gold/split/train.csv"
test_path = "data/gold/split/test.csv"

output_dir = "data/gold/clean_split"
os.makedirs(output_dir, exist_ok=True)

print("Chargement des données...")

train = pd.read_csv(input_path)
test = pd.read_csv(test_path)

# Fusion des deux ensembles
df = pd.concat([train, test], ignore_index=True)

print("\nDataset initial :", df.shape)

# Suppression des doublons exacts sur toutes les colonnes
before = len(df)
df = df.drop_duplicates()
after = len(df)

print("\nDoublons supprimés :", before - after)
print("Dataset après nettoyage :", df.shape)

print("\nRépartition des classes :")
print(df["label"].value_counts())

# Sauvegarde du dataset nettoyé
output_path = f"{output_dir}/dataset_unique.csv"
df.to_csv(output_path, index=False)

print("\nDataset sauvegardé :", output_path)
