
import pandas as pd
import numpy as np

file_path = "data/gold/dataset_final.csv"
chunksize = 100_000

total_rows = 0
missing_values = 0
infinite_values = 0

label_counts = {}
attack_counts = {}
column_types = None

print("Validation du dataset par blocs...")

for chunk in pd.read_csv(file_path, chunksize=chunksize):

    total_rows += len(chunk)

    # Valeurs manquantes
    missing_values += chunk.isnull().sum().sum()

    # Valeurs infinies
    numeric_df = chunk.select_dtypes(include=np.number)
    infinite_values += np.isinf(numeric_df).sum().sum()

    # Répartition des classes
    for label, count in chunk["label"].value_counts().items():
        label_counts[label] = label_counts.get(label, 0) + count

    # Répartition des types d'attaques
    for attack, count in chunk["attack_type"].value_counts().items():
        attack_counts[attack] = attack_counts.get(attack, 0) + count

    # Types des colonnes
    if column_types is None:
        column_types = chunk.dtypes.value_counts()

print("\n========== VALIDATION DU DATASET ==========")

print("\nNombre total de lignes :", total_rows)
print("Nombre de colonnes :", len(chunk.columns))

print("\n=== REPARTITION DES CLASSES ===")
for label, count in label_counts.items():
    percentage = count / total_rows * 100
    print(f"{label}: {count} ({percentage:.2f} %)")

print("\n=== TYPES DE DONNEES ===")
print(column_types)

print("\n=== VALEURS MANQUANTES ===")
print(missing_values)

print("\n=== VALEURS INFINIES ===")
print(infinite_values)

print("\n=== TYPES D'ATTAQUES ===")
for attack, count in attack_counts.items():
    print(f"{attack}: {count}")

print("\nValidation terminée.")
