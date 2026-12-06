
import pandas as pd
import joblib

# ==========================================
# 1. CHARGER LES MODELES
# ==========================================

rf = joblib.load("models/random_forest_group.pkl")
lgb = joblib.load("models/lightgbm_group.pkl")

# ==========================================
# 2. IMPORTANCE RANDOM FOREST
# ==========================================

rf_features = rf.feature_names_in_
rf_importances = rf.feature_importances_

rf_df = pd.DataFrame({
    "Caracteristique": rf_features,
    "Importance": rf_importances
})

rf_df = rf_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== RANDOM FOREST ==========")
print("\nTop 15 caractéristiques :")
print(rf_df.head(15).to_string(index=False))

# ==========================================
# 3. IMPORTANCE LIGHTGBM
# ==========================================

booster = lgb.booster_

lgb_features = booster.feature_name()

lgb_importances = booster.feature_importance(
    importance_type="gain"
)

lgb_df = pd.DataFrame({
    "Caracteristique": lgb_features,
    "Importance": lgb_importances
})

lgb_df = lgb_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== LIGHTGBM ==========")
print("\nTop 15 caractéristiques :")
print(lgb_df.head(15).to_string(index=False))

# ==========================================
# 4. ENREGISTRER LES RESULTATS
# ==========================================

rf_df.to_csv(
    "models/random_forest_importance.csv",
    index=False
)

lgb_df.to_csv(
    "models/lightgbm_importance.csv",
    index=False
)

print("\nFichiers enregistrés dans models/")
print("\n===== ANALYSE TERMINEE =====")
