
import pandas as pd
from pathlib import Path

# =====================================
# 1. CHEMINS
# =====================================

benign_path = Path("data/silver/benign_clean.csv")

attack_folder = Path("data/silver/DDoS-UDP_Flood")

output_folder = Path("data/gold")
output_folder.mkdir(parents=True, exist_ok=True)

output_path = output_folder / "dataset_final.csv"

# =====================================
# 2. VERIFICATION DES FICHIERS
# =====================================

attack_files = sorted(attack_folder.glob("*.csv"))

if not benign_path.exists():
    raise FileNotFoundError("Fichier BENIGN introuvable")

if not attack_files:
    raise FileNotFoundError("Aucun fichier ATTACK trouvé")

print("Nombre de fichiers d'attaque :", len(attack_files))

# Colonnes communes attendues
benign_columns = pd.read_csv(benign_path, nrows=0).columns.tolist()

feature_columns = [
    col for col in benign_columns
    if col not in ["label", "attack_type"]
]

final_columns = feature_columns + ["label", "attack_type"]

# =====================================
# 3. FUSION PROGRESSIVE
# =====================================

sources = [benign_path] + attack_files

total_rows = 0
first_file = True

for file_path in sources:

    print("\nLecture :", file_path.name)

    for chunk in pd.read_csv(file_path, chunksize=100000):

        # Vérifier les caractéristiques
        missing = set(feature_columns) - set(chunk.columns)
        extra = set(chunk.columns) - set(final_columns)

        if missing or extra:
            raise ValueError(
                f"Colonnes incompatibles dans {file_path.name}. "
                f"Manquantes : {missing}, supplémentaires : {extra}"
            )

        # Ajouter les informations de classification
        if "label" not in chunk.columns:
            chunk["label"] = "BENIGN"

        if "attack_type" not in chunk.columns:
            chunk["attack_type"] = "BENIGN"

        # Uniformiser l'ordre des colonnes
        chunk = chunk[final_columns]

        # Sauvegarder progressivement
        chunk.to_csv(
            output_path,
            mode="w" if first_file else "a",
            header=first_file,
            index=False
        )

        first_file = False
        total_rows += len(chunk)

    print("Fichier traité :", file_path.name)

# =====================================
# 4. RESULTAT
# =====================================

print("\n========== DATASET FINAL ==========")
print("Total des observations :", total_rows)
print("Fichier créé :", output_path)

