import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

file_path = BASE_DIR / "data/gold/predictions.csv"

df = pd.read_csv(file_path)

total = len(df)

benign = (df["prediction"] == "BENIGN").sum()
attack = (df["prediction"] == "ATTACK").sum()

benign_percent = benign / total * 100
attack_percent = attack / total * 100

print("\n========== RAPPORT DE DÉTECTION IoT ==========")

print("Total analysé :", total)

print("\nTrafic normal :", benign)
print("Pourcentage normal :", round(benign_percent, 2), "%")

print("\nTrafic suspect :", attack)
print("Pourcentage suspect :", round(attack_percent, 2), "%")

print("\n========== ÉTAT DU RÉSEAU ==========")

if attack > 0:
    print("ALERTE : du trafic classé ATTACK a été détecté !")
else:
    print("Réseau : aucun trafic classé ATTACK détecté.")

print("\nAnalyse terminée.")