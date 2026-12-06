
import pandas as pd
import numpy as np
from pathlib import Path

# Dossier source
input_folder = Path("data/raw/CSV/DDoS-UDP_Flood")

# Dossier de destination
output_folder = Path("data/silver/DDoS-UDP_Flood")
output_folder.mkdir(parents=True, exist_ok=True)

# Récupérer tous les CSV
csv_files = sorted(input_folder.glob("*.csv"))

print("Nombre de fichiers trouvés :", len(csv_files))

total_before = 0
total_after = 0

# Traitement automatique
for file_path in csv_files:

    print("\nTraitement :", file_path.name)

    # Lire le fichier
    df = pd.read_csv(file_path)

    original_rows = len(df)
    total_before += original_rows

    # Remplacer les valeurs infinies
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Supprimer les lignes incomplètes
    df.dropna(inplace=True)

    # Ajouter les étiquettes
    df["label"] = "ATTACK"
    df["attack_type"] = "DDoS-UDP_Flood"

    # Sauvegarder le fichier nettoyé
    output_path = output_folder / file_path.name
    df.to_csv(output_path, index=False)

    total_after += len(df)

    print("Lignes originales :", original_rows)
    print("Lignes après nettoyage :", len(df))
    print("Lignes supprimées :", original_rows - len(df))

# Résumé final
print("\n========== RÉSUMÉ ==========")
print("Nombre de fichiers traités :", len(csv_files))
print("Total des lignes originales :", total_before)
print("Total des lignes nettoyées :", total_after)
print("Total des lignes supprimées :", total_before - total_after)

print("\nTous les fichiers ont été sauvegardés dans :", output_folder)
