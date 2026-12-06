
import pandas as pd
import numpy as np
import os
from glob import glob

BENIGN_DIR = "data/raw/CSV/Benign_Final"
ATTACK_DIR = "data/raw/CSV/DDoS-UDP_Flood"

OUTPUT_DIR = "data/gold/group_split"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MAX_PER_FILE = 20000

# Fichiers réservés au test
TEST_FILES = {
    "BenignTraffic2.pcap.csv",
    "BenignTraffic3.pcap.csv",
    "DDoS-UDP_Flood17.pcap.csv",
    "DDoS-UDP_Flood18.pcap.csv",
    "DDoS-UDP_Flood19.pcap.csv",
    "DDoS-UDP_Flood20.pcap.csv"
}

train_parts = []
test_parts = []

def process_file(file_path, label):

    print("\nTraitement :", os.path.basename(file_path))

    df = pd.read_csv(file_path)

    # Nettoyage
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    # Ajouter les informations
    df["label"] = label
    df["source_file"] = os.path.basename(file_path)

    # Échantillonnage
    df = df.sample(
        n=min(MAX_PER_FILE, len(df)),
        random_state=42
    )

    return df


# Fichiers BENIGN
benign_files = glob(os.path.join(BENIGN_DIR, "*.csv"))

# Fichiers ATTACK
attack_files = glob(os.path.join(ATTACK_DIR, "*.csv"))

print("Nombre de fichiers BENIGN :", len(benign_files))
print("Nombre de fichiers ATTACK :", len(attack_files))

all_files = (
    [(f, "BENIGN") for f in benign_files]
    + [(f, "ATTACK") for f in attack_files]
)

for file_path, label in all_files:

    filename = os.path.basename(file_path)

    df = process_file(file_path, label)

    if filename in TEST_FILES:
        test_parts.append(df)
    else:
        train_parts.append(df)

# Fusion
train = pd.concat(train_parts, ignore_index=True)
test = pd.concat(test_parts, ignore_index=True)

# Vérifier que les fichiers sont bien séparés
train_sources = set(train["source_file"])
test_sources = set(test["source_file"])

assert train_sources.isdisjoint(test_sources)

# Équilibrage des classes dans chaque ensemble
def balance_dataset(df):

    benign = df[df["label"] == "BENIGN"]
    attack = df[df["label"] == "ATTACK"]

    n = min(len(benign), len(attack))

    benign = benign.sample(n=n, random_state=42)
    attack = attack.sample(n=n, random_state=42)

    result = pd.concat([benign, attack])
    return result.sample(frac=1, random_state=42).reset_index(drop=True)


train = balance_dataset(train)
test = balance_dataset(test)

# Sauvegarde
train.to_csv(f"{OUTPUT_DIR}/train.csv", index=False)
test.to_csv(f"{OUTPUT_DIR}/test.csv", index=False)

print("\n========== RESULTATS ==========")

print("\nTRAIN :", train.shape)
print(train["label"].value_counts())

print("\nTEST :", test.shape)
print(test["label"].value_counts())

print("\nFichiers Train :", len(train_sources))
print("Fichiers Test :", len(test_sources))

print("\nFichiers réservés au test :")
for filename in sorted(test_sources):
    print("-", filename)

print("\nDataset sauvegardé dans :", OUTPUT_DIR)
