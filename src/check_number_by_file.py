
import pandas as pd
import os
from glob import glob

folders = {
    "BENIGN": "data/raw/CSV/Benign_Final",
    "ATTACK": "data/raw/CSV/DDoS-UDP_Flood"
}

print("========== ANALYSE DE NUMBER PAR FICHIER ==========")

for label, folder in folders.items():

    files = glob(os.path.join(folder, "*.csv"))

    print(f"\n\nCLASSE : {label}")
    print("Nombre de fichiers :", len(files))

    for file in files:

        counts = {}

        for chunk in pd.read_csv(
            file,
            usecols=["Number"],
            chunksize=100_000
        ):
            values = chunk["Number"].value_counts()

            for value, count in values.items():
                counts[value] = counts.get(value, 0) + count

        total = sum(counts.values())

        most_common = sorted(
            counts.items(),
            key=lambda x: x[1],
            reverse=True
        )[:5]

        print("\nFichier :", os.path.basename(file))
        print("Total :", total)
        print("Valeurs les plus fréquentes :", most_common)

print("\nAnalyse terminée.")
