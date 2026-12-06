
import pandas as pd
import os

input_path = "data/gold/dataset_final.csv"
output_path = "data/gold/dataset_prepared.csv"

chunksize = 100_000

# Colonnes sans information utile
columns_to_drop = ["Telnet", "SMTP", "attack_type"]

first_chunk = True
total_rows = 0

os.makedirs("data/gold", exist_ok=True)

print("Préparation du dataset pour le Machine Learning...")

for chunk in pd.read_csv(input_path, chunksize=chunksize):

    # Supprimer les colonnes inutiles
    chunk.drop(columns=columns_to_drop, inplace=True)

    # Sauvegarder progressivement
    chunk.to_csv(
        output_path,
        mode="w" if first_chunk else "a",
        header=first_chunk,
        index=False
    )

    total_rows += len(chunk)
    first_chunk = False

    print(f"{total_rows} lignes préparées...")

print("\n========== PRÉPARATION TERMINÉE ==========")
print("Total des lignes :", total_rows)
print("Fichier créé :", output_path)
print("Nombre de colonnes restantes :", len(chunk.columns))
