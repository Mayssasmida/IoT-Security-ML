
import pandas as pd
import numpy as np
import os

# =====================================
# 1. CHARGEMENT DU DATASET
# =====================================

file_path = "data/raw/CSV/Benign_Final/BenignTraffic.pcap.csv"

df = pd.read_csv(file_path)

print("Dataset original :", df.shape)

# =====================================
# 2. IDENTIFICATION DES PROBLEMES
# =====================================

print("\nValeurs manquantes :")
print(df.isnull().sum().sum())

print("\nValeurs infinies :")
print(np.isinf(df.select_dtypes(include=np.number)).sum().sum())

print("\nDoublons :")
print(df.duplicated().sum())

# =====================================
# 3. TRAITEMENT DES VALEURS INFINIES
# =====================================

df.replace([np.inf, -np.inf], np.nan, inplace=True)

# =====================================
# 4. SUPPRESSION DES LIGNES INCOMPLETES
# =====================================

df.dropna(inplace=True)

print("\nAprès nettoyage :", df.shape)

print("Valeurs manquantes restantes :",
      df.isnull().sum().sum())

print("Valeurs infinies restantes :",
      np.isinf(df.select_dtypes(include=np.number)).sum().sum())

# =====================================
# 5. AJOUT DE LA COLONNE LABEL
# =====================================

df["label"] = "BENIGN"

# =====================================
# 6. SAUVEGARDE DU DATASET PROPRE
# =====================================

output_path = "data/silver/benign_clean.csv"

os.makedirs("data/silver", exist_ok=True)

df.to_csv(output_path, index=False)

print("\nDataset nettoyé sauvegardé dans :", output_path)
print("Nombre de colonnes :", len(df.columns))
print("Nombre de lignes :", len(df))
