
import time
import joblib
import pandas as pd

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Chargement des donnees
test = pd.read_csv(
    BASE_DIR / "data/gold/group_split/test_unseen.csv"
)

excluded = ["label", "source_file", "Number", "AVG"]
X_test = test.drop(columns=excluded, errors="ignore")

# Chargement des modeles
models = {
    "Random Forest": BASE_DIR / "models/random_forest_group.pkl",
    "LightGBM": BASE_DIR / "models/lightgbm_group.pkl"
}

results = []

print("========== BENCHMARK DES MODELES ==========")
print("Nombre de lignes :", len(X_test))

for name, path in models.items():

    print(f"\n--- {name} ---")

    model = joblib.load(path)

    # Prediction de chauffe
    model.predict(X_test)

    # Mesurer 5 executions
    times = []

    for i in range(5):
        start = time.perf_counter()
        model.predict(X_test)
        end = time.perf_counter()

        times.append(end - start)

    average_time = sum(times) / len(times)

    rows_per_second = len(X_test) / average_time

    model_size_mb = path.stat().st_size / (1024 * 1024)

    result = {
        "Modele": name,
        "Temps_moyen_secondes": average_time,
        "Debit_lignes_seconde": rows_per_second,
        "Taille_modele_MB": model_size_mb
    }

    results.append(result)

    print(f"Temps moyen : {average_time:.4f} secondes")
    print(f"Debit : {rows_per_second:.2f} lignes/seconde")
    print(f"Taille : {model_size_mb:.4f} MB")

# Tableau comparatif
df = pd.DataFrame(results)

output = BASE_DIR / "models/benchmark_results.csv"
df.to_csv(output, index=False)

print("\n========== COMPARAISON EFFICACITE ==========")
print(df.to_string(index=False))

print("\nResultats sauvegardes :", output)
