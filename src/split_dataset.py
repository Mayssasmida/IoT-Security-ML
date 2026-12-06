
import pandas as pd
from sklearn.model_selection import train_test_split
import os

input_path = "data/gold/dataset_prepared.csv"
output_dir = "data/gold/split"

os.makedirs(output_dir, exist_ok=True)

chunksize = 100_000

benign_samples = []
attack_samples = []

benign_per_chunk = 25_000
attack_per_chunk = 2_000

print("Lecture du dataset complet par blocs...")

for i, chunk in enumerate(
    pd.read_csv(input_path, chunksize=chunksize)
):

    benign = chunk[chunk["label"] == "BENIGN"]
    attack = chunk[chunk["label"] == "ATTACK"]

    if len(benign) > 0:
        benign_samples.append(
            benign.sample(
                n=min(benign_per_chunk, len(benign)),
                random_state=42 + i
            )
        )

    if len(attack) > 0:
        attack_samples.append(
            attack.sample(
                n=min(attack_per_chunk, len(attack)),
                random_state=42 + i
            )
        )

# Fusion des échantillons
benign_df = pd.concat(benign_samples, ignore_index=True)
attack_df = pd.concat(attack_samples, ignore_index=True)

print("\nÉchantillons disponibles :")
print("BENIGN :", len(benign_df))
print("ATTACK :", len(attack_df))

# Même nombre d'observations pour chaque classe
n = min(100_000, len(benign_df), len(attack_df))

benign_df = benign_df.sample(n=n, random_state=42)
attack_df = attack_df.sample(n=n, random_state=42)

df = pd.concat([benign_df, attack_df], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print("\n=== DATASET EQUILIBRE ===")
print(df["label"].value_counts())

# Séparation des variables
X = df.drop(columns=["label"])
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Sauvegarde
train_df = X_train.copy()
train_df["label"] = y_train

test_df = X_test.copy()
test_df["label"] = y_test

train_df.to_csv(f"{output_dir}/train.csv", index=False)
test_df.to_csv(f"{output_dir}/test.csv", index=False)

print("\n=== RESULTAT FINAL ===")
print("Train :", train_df.shape)
print("Test :", test_df.shape)

print("\nClasses Train :")
print(y_train.value_counts())

print("\nClasses Test :")
print(y_test.value_counts())

print("\nFichiers sauvegardés dans :", output_dir)
