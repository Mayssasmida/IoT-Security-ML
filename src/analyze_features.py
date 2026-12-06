
import pandas as pd
import numpy as np

file_path = "data/gold/dataset_final.csv"
chunksize = 100_000
sample_size = 500

samples = []
label_counts = {}
attack_counts = {}
total_rows = 0

print("Analyse globale par échantillonnage...")

for chunk in pd.read_csv(file_path, chunksize=chunksize):

    total_rows += len(chunk)

    # Comptage exact des classes
    for label, count in chunk["label"].value_counts().items():
        label_counts[label] = label_counts.get(label, 0) + count

    for attack, count in chunk["attack_type"].value_counts().items():
        attack_counts[attack] = attack_counts.get(attack, 0) + count

    # Échantillon aléatoire de chaque bloc
    samples.append(
        chunk.sample(n=min(sample_size, len(chunk)), random_state=42)
    )

df = pd.concat(samples, ignore_index=True)

print("\n=== INFORMATIONS GENERALES ===")
print("Nombre total de lignes :", total_rows)
print("Taille de l'échantillon :", len(df))
print("Nombre de colonnes :", len(df.columns))

print("\n=== REPARTITION EXACTE DES CLASSES ===")
for label, count in label_counts.items():
    print(f"{label}: {count} ({count / total_rows * 100:.2f} %)")

print("\n=== TYPES D'ATTAQUES ===")
for attack, count in attack_counts.items():
    print(f"{attack}: {count}")

print("\n=== COLONNES CONSTANTES DANS L'ECHANTILLON ===")
constant_cols = [
    col for col in df.columns
    if df[col].nunique(dropna=False) <= 1
]
print(constant_cols)

print("\n=== NOMBRE DE VALEURS DISTINCTES ===")
for col in df.columns:
    print(f"{col}: {df[col].nunique()}")

print("\n=== STATISTIQUES NUMERIQUES ===")
print(df.select_dtypes(include=np.number).describe().T)

print("\nAnalyse terminée.")
