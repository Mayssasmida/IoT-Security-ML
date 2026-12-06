
import pandas as pd
import numpy as np

file_path = "data/raw/CSV/DDoS-UDP_Flood/DDoS-UDP_Flood.pcap.csv"

df = pd.read_csv(file_path)

# 1. Valeurs infinies par colonne
print("\n=== INFINIES PAR COLONNE ===")

numeric_df = df.select_dtypes(include=np.number)
print(np.isinf(numeric_df).sum()[np.isinf(numeric_df).sum() > 0])

# 2. Valeurs manquantes par colonne
print("\n=== VALEURS MANQUANTES ===")
print(df.isnull().sum()[df.isnull().sum() > 0])

# 3. Vérifier les lignes concernées
missing_rows = df.isnull().any(axis=1)

infinite_rows = pd.Series(
    np.isinf(numeric_df).any(axis=1),
    index=df.index
)

print("\nLignes avec valeurs manquantes :", missing_rows.sum())
print("Lignes avec valeurs infinies :", infinite_rows.sum())

print(
    "Lignes avec les deux problèmes :",
    (missing_rows & infinite_rows).sum()
)

# 4. Examiner les doublons
print("\n=== DOUBLONS ===")
print("Nombre total :", df.duplicated().sum())

print("\nExemples de lignes dupliquées :")
print(df[df.duplicated(keep=False)].head(10))
