
import pandas as pd
import numpy as np

file_path = "data/gold/dataset_final.csv"

chunksize = 100_000
sample_per_class = 10_000

# Stockage des échantillons
benign_samples = []
attack_samples = []

# Vérification des colonnes constantes
global_min = None
global_max = None

print("Analyse des caractéristiques...")

for chunk in pd.read_csv(file_path, chunksize=chunksize):

    numeric_cols = chunk.select_dtypes(include=np.number).columns

    # Min et max globaux
    chunk_min = chunk[numeric_cols].min()
    chunk_max = chunk[numeric_cols].max()

    if global_min is None:
        global_min = chunk_min
        global_max = chunk_max
    else:
        global_min = pd.concat([global_min, chunk_min], axis=1).min(axis=1)
        global_max = pd.concat([global_max, chunk_max], axis=1).max(axis=1)

    # Échantillonnage séparé des deux classes
    benign = chunk[chunk["label"] == "BENIGN"]
    attack = chunk[chunk["label"] == "ATTACK"]

    if len(benign) > 0:
        benign_samples.append(
            benign.sample(
                n=min(500, len(benign)),
                random_state=42
            )
        )

    if len(attack) > 0:
        attack_samples.append(
            attack.sample(
                n=min(500, len(attack)),
                random_state=42
            )
        )

# Vérification des colonnes constantes
constant_cols = global_min[global_min == global_max].index.tolist()

print("\n=== COLONNES NUMERIQUES CONSTANTES ===")
print(constant_cols)

# Construire un échantillon équilibré
benign_df = pd.concat(benign_samples, ignore_index=True)
attack_df = pd.concat(attack_samples, ignore_index=True)

benign_df = benign_df.sample(
    n=min(sample_per_class, len(benign_df)),
    random_state=42
)

attack_df = attack_df.sample(
    n=min(sample_per_class, len(attack_df)),
    random_state=42
)

sample_df = pd.concat(
    [benign_df, attack_df],
    ignore_index=True
)

# Corrélations entre variables numériques
X = sample_df.drop(columns=["label", "attack_type"])

correlation = X.corr().abs()

print("\n=== PAIRES DE VARIABLES TRES CORRELEES ===")

for i in range(len(correlation.columns)):
    for j in range(i + 1, len(correlation.columns)):

        value = correlation.iloc[i, j]

        if value >= 0.95:
            col1 = correlation.columns[i]
            col2 = correlation.columns[j]

            print(f"{col1} <-> {col2} : {value:.4f}")

print("\n=== TAILLE DE L'ECHANTILLON EQUILIBRE ===")
print(sample_df["label"].value_counts())

print("\nAnalyse terminée.")
