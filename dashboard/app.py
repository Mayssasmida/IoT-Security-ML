
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "gold"
TRAIN_PATH = DATA_DIR / "group_split" / "train.csv"

COMPARISON_PATH = MODELS_DIR / "comparison_results.csv"

HISTORY_PATH = BASE_DIR / "logs" / "detection_history.csv"

st.set_page_config(
    page_title="IoT Security",
    page_icon="🛡️",
    layout="wide"
)


# ==========================================================
# 2. STYLE
# ==========================================================

st.markdown("""
<style>
    .main-title {
        font-size: 32px;
        font-weight: bold;
        color: #008C95;
    }

    .subtitle {
        font-size: 16px;
        color: #777777;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. CHARGEMENT DES MODELES
# ==========================================================

@st.cache_resource
def load_model(model_name):

    model_paths = {
        "Random Forest": MODELS_DIR / "random_forest_group.pkl",
        "LightGBM": MODELS_DIR / "lightgbm_group.pkl"
    }

    model_path = model_paths[model_name]

    if not model_path.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {model_path}"
        )

    return joblib.load(model_path)


# ==========================================================
# 4. CHARGEMENT DES CARACTERISTIQUES
# ==========================================================

@st.cache_data
def load_features():

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Fichier train.csv introuvable : {TRAIN_PATH}"
        )

    df = pd.read_csv(TRAIN_PATH, nrows=5)

    excluded_columns = [
        "label",
        "source_file",
        "Number",
        "AVG"
    ]

    features = [
        col for col in df.columns
        if col not in excluded_columns
    ]

    return features


# ==========================================================
# 5. HISTORIQUE DES DETECTIONS
# ==========================================================

def save_detection_history(
    filename,
    model_name,
    total,
    benign,
    attack
):

    HISTORY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    new_record = pd.DataFrame([{
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "fichier": filename,
        "modele": model_name,
        "total": total,
        "benign": benign,
        "attack": attack,
        "pourcentage_attack": round(
            attack / total * 100, 2
        ) if total > 0 else 0
    }])

    # Vérifier si l'historique existe et n'est pas vide

    if (
        HISTORY_PATH.exists()
        and HISTORY_PATH.stat().st_size > 0
    ):

        try:

            old_history = pd.read_csv(HISTORY_PATH)

            history = pd.concat(
                [old_history, new_record],
                ignore_index=True
            )

        except pd.errors.EmptyDataError:

            history = new_record

    else:

        history = new_record

    history.to_csv(
        HISTORY_PATH,
        index=False
    )


def load_detection_history():

    if (
        HISTORY_PATH.exists()
        and HISTORY_PATH.stat().st_size > 0
    ):

        try:

            return pd.read_csv(HISTORY_PATH)

        except pd.errors.EmptyDataError:

            return pd.DataFrame()

    return pd.DataFrame()


# ==========================================================
# 6. PREDICTION
# ==========================================================

def predict_with_model(model, X):

    # Effectuer les prédictions
    predictions = model.predict(X)

    # Convertir les classes numériques en labels
    mapping = {
        0: "BENIGN",
        1: "ATTACK",
        "0": "BENIGN",
        "1": "ATTACK",
        "BENIGN": "BENIGN",
        "ATTACK": "ATTACK"
    }

    predictions = pd.Series(predictions).map(mapping)

    # Vérifier les résultats
    if predictions.isna().any():
        raise ValueError("Classe de prédiction inconnue.")

    predictions = predictions.to_numpy()

    # Calculer la confiance
    confidence = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        confidence = probabilities.max(axis=1) * 100

    return predictions, confidence

#==========================================================
# 7. EVALUATION
# ==========================================================

def show_evaluation(y_true, y_pred, model_name):

    st.subheader(f"📊 Évaluation - {model_name}")

    # Conversion des vraies classes en texte
    y_true = pd.Series(y_true).astype(str).str.strip()

    # Conversion des prédictions en texte
    y_pred = pd.Series(y_pred).astype(str).str.strip()

    # Correspondance des classes
    mapping = {
        "0": "BENIGN",
        "1": "ATTACK",
        "BENIGN": "BENIGN",
        "ATTACK": "ATTACK"
    }

    y_true = y_true.map(mapping)
    y_pred = y_pred.map(mapping)

    # Vérification des données
    if y_true.isna().any() or y_pred.isna().any():
        st.error("Erreur : certaines classes sont inconnues.")
        return

    # Calcul des métriques
    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        pos_label="ATTACK",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        pos_label="ATTACK",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        pos_label="ATTACK",
        zero_division=0
    )

    # Affichage des métriques
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    col2.metric("Precision", f"{precision * 100:.2f}%")
    col3.metric("Recall", f"{recall * 100:.2f}%")
    col4.metric("F1-score", f"{f1 * 100:.2f}%")

    # Matrice de confusion
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=["BENIGN", "ATTACK"]
    )

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=["BENIGN prédit", "ATTACK prédit"],
            y=["BENIGN réel", "ATTACK réel"],
            text=cm,
            texttemplate="%{text}",
            colorscale="Blues"
        )
    )

    fig.update_layout(
        title=f"Matrice de confusion - {model_name}",
        xaxis_title="Prédiction",
        yaxis_title="Valeur réelle"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Rapport de classification
    st.subheader("📋 Rapport de classification")

    report = classification_report(
        y_true,
        y_pred,
        labels=["BENIGN", "ATTACK"],
        target_names=["BENIGN", "ATTACK"],
        zero_division=0,
        output_dict=True
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.style.format({
            "precision": "{:.4f}",
            "recall": "{:.4f}",
            "f1-score": "{:.4f}"
        }),
        use_container_width=True
    )

# ==========================================================
# 8. NAVIGATION
# ==========================================================

st.sidebar.title("🛡️ IoT Security")

page = st.sidebar.radio(
    "Navigation",
    [
        "Détection",
        "Historique"
    ]
)


# ==========================================================
# 9. PAGE DETECTION
# ==========================================================

if page == "Détection":

    st.markdown(
        '<p class="main-title">Détection du trafic IoT compromis</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">'
        'Système de détection des trafics normaux et suspects '
        'à l’aide du Machine Learning.'
        '</p>',
        unsafe_allow_html=True
    )

    st.divider()

    # ------------------------------------------------------
    # Choix du modèle
    # ------------------------------------------------------

    st.sidebar.subheader("⚙️ Configuration")

    model_choice = st.sidebar.selectbox(
        "Choisir le modèle",
        [
            "Random Forest",
            "LightGBM",
            "Comparer les deux"
        ]
    )

    # ------------------------------------------------------
    # Comparaison des modèles
    # ------------------------------------------------------

    if COMPARISON_PATH.exists():

        comparison_df = pd.read_csv(COMPARISON_PATH)

        st.subheader(
            "🏆 Comparaison des performances des modèles"
        )

        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True
        )

        col1, col2 = st.columns(2)

        with col1:

            if "Accuracy" in comparison_df.columns:

                fig_accuracy = px.bar(
                    comparison_df,
                    x="Modèle",
                    y="Accuracy",
                    title="Comparaison de l'Accuracy",
                    text_auto=".4f"
                )

                st.plotly_chart(
                    fig_accuracy,
                    use_container_width=True
                )

        with col2:

            if "Temps entraînement (s)" in comparison_df.columns:

                fig_time = px.bar(
                    comparison_df,
                    x="Modèle",
                    y="Temps entraînement (s)",
                    title="Temps d'entraînement",
                    text_auto=".3f"
                )

                st.plotly_chart(
                    fig_time,
                    use_container_width=True
                )

    else:

        st.warning(
            "Le fichier comparison_results.csv est introuvable."
        )

    st.divider()

    # ------------------------------------------------------
    # Importation CSV
    # ------------------------------------------------------

    st.subheader("📁 Importer un fichier CSV")

    uploaded_file = st.file_uploader(
        "Choisir un fichier contenant le trafic réseau",
        type=["csv"],
        key="csv_uploader"
    )

    if uploaded_file is not None:

        st.success(
            f"Fichier importé : {uploaded_file.name}"
        )

        if st.button(
            "🚀 Lancer la détection",
            type="primary"
        ):

            try:

                # Lecture du fichier

                df = pd.read_csv(uploaded_file)

                st.info(
                    f"Nombre de lignes importées : {len(df)}"
                )

                # Chargement des caractéristiques

                features = load_features()

                missing_features = [
                    col for col in features
                    if col not in df.columns
                ]

                if missing_features:

                    st.error(
                        "Certaines caractéristiques sont absentes "
                        "du fichier CSV."
                    )

                    st.write(
                        "Colonnes manquantes :",
                        missing_features
                    )

                    st.stop()

                # Préparation des données

                X = df[features].copy()

                for column in features:

                    X[column] = pd.to_numeric(
                        X[column],
                        errors="coerce"
                    )

                valid_rows = X.notna().all(axis=1)

                invalid_count = int(
                    (~valid_rows).sum()
                )

                X = X.loc[valid_rows].copy()

                original_valid = df.loc[valid_rows].copy()

                if X.empty:

                    st.error(
                        "Aucune ligne valide à analyser."
                    )

                    st.stop()

                if invalid_count > 0:

                    st.warning(
                        f"{invalid_count} ligne(s) ignorée(s) "
                        "à cause de valeurs manquantes ou non numériques."
                    )

                # --------------------------------------------------
                # Prédiction avec les modèles
                # --------------------------------------------------

                if model_choice == "Comparer les deux":

                    rf_model = load_model("Random Forest")

                    lgbm_model = load_model("LightGBM")

                    pred_rf, conf_rf = predict_with_model(
                        rf_model,
                        X
                    )

                    pred_lgbm, conf_lgbm = predict_with_model(
                        lgbm_model,
                        X
                    )

                    results = original_valid.copy()

                    results["prediction_RF"] = pred_rf

                    results["prediction_LightGBM"] = pred_lgbm

                    results["accord_modeles"] = (
                        results["prediction_RF"]
                        == results["prediction_LightGBM"]
                    )

                    if conf_rf is not None:

                        results["confidence_RF"] = conf_rf

                    if conf_lgbm is not None:

                        results["confidence_LightGBM"] = conf_lgbm

                    # Random Forest est utilisé comme référence
                    # pour les statistiques générales.

                    results["prediction"] = pred_rf

                    predictions = pred_rf

                    history_model = "Random Forest + LightGBM"

                else:

                    model = load_model(model_choice)

                    predictions, confidence = predict_with_model(
                        model,
                        X
                    )

                    results = original_valid.copy()

                    results["prediction"] = predictions

                    if confidence is not None:

                        results["confidence"] = confidence

                    history_model = model_choice

                # --------------------------------------------------
                # Statistiques
                # --------------------------------------------------

                total = len(results)

                benign = int(
                    (results["prediction"] == "BENIGN").sum()
                )

                attack = int(
                    (results["prediction"] == "ATTACK").sum()
                )

                percentage_attack = (
                    attack / total * 100
                    if total > 0 else 0
                )

                # --------------------------------------------------
                # Enregistrement historique
                # --------------------------------------------------

                save_detection_history(
                    filename=uploaded_file.name,
                    model_name=history_model,
                    total=total,
                    benign=benign,
                    attack=attack
                )

                # --------------------------------------------------
                # Sauvegarde des résultats dans la session
                # --------------------------------------------------

                st.session_state["results"] = results

                st.session_state["model_choice"] = model_choice

                st.session_state["total"] = total

                st.session_state["benign"] = benign

                st.session_state["attack"] = attack

                st.session_state["percentage_attack"] = percentage_attack

                st.session_state["source_file"] = uploaded_file.name

                st.session_state["history_saved"] = True

                if model_choice == "Comparer les deux":

                    st.session_state["confidence"] = conf_rf

                else:

                    st.session_state["confidence"] = confidence

                # Evaluation si le fichier contient label

                if "label" in original_valid.columns:

                    st.session_state["y_true"] = (
                        original_valid["label"]
                        .astype(str)
                        .str.strip()
                        .values
                    )

                else:

                    st.session_state["y_true"] = None

                st.success(
                    "Détection terminée et historique enregistré !"
                )

            except Exception as e:

                st.error(
                    f"Une erreur est survenue : {e}"
                )

    # ------------------------------------------------------
    # AFFICHAGE DES RESULTATS
    # ------------------------------------------------------

    if "results" in st.session_state:

        results = st.session_state["results"]

        current_model = st.session_state["model_choice"]

        total = st.session_state["total"]

        benign = st.session_state["benign"]

        attack = st.session_state["attack"]

        percentage_attack = st.session_state["percentage_attack"]

        st.divider()

        st.subheader("📊 Résultats de la détection")

        st.caption(
            f"Fichier analysé : {st.session_state['source_file']}"
        )

        # Indicateurs

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total des flux", f"{total:,}")

        col2.metric("Trafic normal", f"{benign:,}")

        col3.metric("Trafic suspect", f"{attack:,}")

        col4.metric("Taux d'attaque", f"{percentage_attack:.2f}%")

        # Alerte

        if attack > 0:

            st.error(
                f"⚠️ ALERTE : {attack:,} flux suspects détectés !"
            )

        else:

            st.success(
                "✅ Aucun trafic suspect détecté."
            )

        # --------------------------------------------------
        # Comparaison RF / LightGBM
        # --------------------------------------------------

        if current_model == "Comparer les deux":

            st.subheader(
                "🔍 Comparaison des prédictions"
            )

            agreement = int(
                results["accord_modeles"].sum()
            )

            disagreement = total - agreement

            col1, col2 = st.columns(2)

            col1.metric(
                "Accord entre les modèles",
                f"{agreement:,}"
            )

            col2.metric(
                "Désaccord entre les modèles",
                f"{disagreement:,}"
            )

            agreement_fig = px.pie(
                names=["Accord", "Désaccord"],
                values=[agreement, disagreement],
                title="Accord entre Random Forest et LightGBM",
                hole=0.4
            )

            st.plotly_chart(
                agreement_fig,
                use_container_width=True
            )

            if disagreement > 0:

                st.warning(
                    "Certains flux ont reçu des prédictions différentes."
                )

        # --------------------------------------------------
        # Graphiques du trafic
        # --------------------------------------------------

        st.subheader(
            "📈 Répartition du trafic détecté"
        )

        traffic_df = pd.DataFrame({
            "Type de trafic": ["BENIGN", "ATTACK"],
            "Nombre de flux": [benign, attack]
        })

        col1, col2 = st.columns(2)

        with col1:

            fig_pie = px.pie(
                traffic_df,
                names="Type de trafic",
                values="Nombre de flux",
                title="Répartition du trafic",
                hole=0.4
            )

            st.plotly_chart(
                fig_pie,
                use_container_width=True
            )

        with col2:

            fig_bar = px.bar(
                traffic_df,
                x="Type de trafic",
                y="Nombre de flux",
                title="Nombre de flux par classe",
                text_auto=True
            )

            st.plotly_chart(
                fig_bar,
                use_container_width=True
            )

        # --------------------------------------------------
        # Evaluation
        # --------------------------------------------------

        y_true = st.session_state.get("y_true")

        if y_true is not None:

            st.divider()

            st.subheader(
                "🎯 Évaluation des prédictions"
            )

            y_true_series = pd.Series(y_true)

            valid_labels = y_true_series.isin(
                ["BENIGN", "ATTACK"]
            )

            if valid_labels.any():

                if current_model == "Comparer les deux":

                    col1, col2 = st.columns(2)

                    with col1:

                        show_evaluation(
                            y_true_series[valid_labels],
                            results.loc[
                                valid_labels.values,
                                "prediction_RF"
                            ],
                            "Random Forest"
                        )

                    with col2:

                        show_evaluation(
                            y_true_series[valid_labels],
                            results.loc[
                                valid_labels.values,
                                "prediction_LightGBM"
                            ],
                            "LightGBM"
                        )

                else:

                    show_evaluation(
                        y_true_series[valid_labels],
                        results.loc[
                            valid_labels.values,
                            "prediction"
                        ],
                        current_model
                    )

            else:

                st.warning(
                    "La colonne label ne contient pas les classes "
                    "BENIGN et ATTACK attendues."
                )

        else:

            st.info(
                "Ce fichier ne contient pas de colonne label. "
                "Les métriques d'évaluation ne peuvent donc pas être calculées."
            )

        # --------------------------------------------------
        # Tableau des résultats
        # --------------------------------------------------

        st.divider()

        st.subheader(
            "📋 Détail des prédictions"
        )

        filter_choice = st.selectbox(
            "Filtrer les résultats",
            [
                "Tous les flux",
                "BENIGN uniquement",
                "ATTACK uniquement"
            ]
        )

        if filter_choice == "BENIGN uniquement":

            display_df = results[
                results["prediction"] == "BENIGN"
            ]

        elif filter_choice == "ATTACK uniquement":

            display_df = results[
                results["prediction"] == "ATTACK"
            ]

        else:

            display_df = results

        st.dataframe(
            display_df,
            use_container_width=True,
            height=400
        )

        # --------------------------------------------------
        # Exportation
        # --------------------------------------------------

        st.subheader(
            "📥 Exporter les résultats"
        )

        csv_data = results.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            label="Télécharger les résultats CSV",
            data=csv_data,
            file_name="iot_predictions.csv",
            mime="text/csv"
        )


# ==========================================================
# 10. PAGE HISTORIQUE
# ==========================================================

elif page == "Historique":

    st.markdown(
        '<p class="main-title">Historique des détections</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">'
        'Consulter les anciennes analyses de trafic IoT.'
        '</p>',
        unsafe_allow_html=True
    )

    st.divider()

    history = load_detection_history()

    if history.empty:

        st.info(
            "Aucune détection enregistrée pour le moment. "
            "Lancez une première analyse depuis la page Détection."
        )

    else:

        # Statistiques générales

        total_analyses = len(history)

        total_flows = int(
            history["total"].sum()
        )

        total_attacks = int(
            history["attack"].sum()
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Nombre d'analyses",
            total_analyses
        )

        col2.metric(
            "Total des flux analysés",
            f"{total_flows:,}"
        )

        col3.metric(
            "Total des flux suspects",
            f"{total_attacks:,}"
        )

        st.divider()

        # Tableau historique

        st.subheader(
            "📋 Liste des détections"
        )

        st.dataframe(
            history.sort_values(
                by="date",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

        # Graphique historique

        st.subheader(
            "📈 Évolution des flux suspects"
        )

        history_chart = history.copy()

        history_chart["date"] = pd.to_datetime(
            history_chart["date"],
            errors="coerce"
        )

        history_chart = history_chart.dropna(
            subset=["date"]
        )

        if not history_chart.empty:

            fig_history = px.bar(
                history_chart,
                x="date",
                y="attack",
                color="modele",
                hover_data=[
                    "fichier",
                    "total",
                    "benign",
                    "pourcentage_attack"
                ],
                title="Nombre de flux suspects par analyse"
            )

            st.plotly_chart(
                fig_history,
                use_container_width=True
            )

        # Exportation historique

        st.subheader(
            "📥 Exporter l'historique"
        )

        history_csv = history.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            label="Télécharger l'historique CSV",
            data=history_csv,
            file_name="detection_history.csv",
            mime="text/csv"
        )

        # Suppression historique

        with st.expander(
            "⚙️ Gestion de l'historique"
        ):

            st.warning(
                "Cette action supprime définitivement le fichier "
                "d'historique local."
            )

            if st.button(
                "Supprimer tout l'historique"
            ):

                if HISTORY_PATH.exists():

                    HISTORY_PATH.unlink()

                st.success(
                    "Historique supprimé."
                )

                st.rerun()
