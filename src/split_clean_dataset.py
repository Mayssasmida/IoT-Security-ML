
import pandas as pd
from sklearn.model_selection import train_test_split
import os

input_path = "data/gold/clean_split/dataset_unique.csv"
output_dir = "data/gold/clean_split"

os.makedirs(output_dir, exist_ok=True)

print("Chargement du dataset nettoyé...")

df = pd.read_csv(input_path)

print("Dataset initial :", df.shape)

X = df.drop(columns=["label"])
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

train_df = X_train.copy()
train_df["label"] = y_train

test_df = X_test.copy()
test_df["label"] = y_test

train_df.to_csv(
    f"{output_dir}/train.csv",
    index=False
)

test_df.to_csv(
    f"{output_dir}/test.csv",
    index=False
)

print("\n========== SEPARATION FINALE ==========")

print("Train :", train_df.shape)
print("Test :", test_df.shape)

print("\nRépartition Train :")
print(y_train.value_counts())

print("\nRépartition Test :")
print(y_test.value_counts())

print("\nPourcentages Train :")
print(y_train.value_counts(normalize=True) * 100)

print("\nPourcentages Test :")
print(y_test.value_counts(normalize=True) * 100)

print("\nFichiers sauvegardés dans :", output_dir)
