# 🔐 IoT Security – Détection du trafic IoT compromis par Machine Learning

## 📌 Présentation du projet

Ce projet consiste à développer un système intelligent de détection du trafic réseau IoT compromis en utilisant des techniques de Machine Learning.

L'objectif est d'analyser le trafic réseau, d'identifier les comportements suspects et de distinguer les communications normales des communications malveillantes.

Le système s'appuie sur deux modèles de Machine Learning : **Random Forest** et **LightGBM**, ainsi que sur une interface interactive développée avec Streamlit pour visualiser les résultats de détection.

## 🎯 Objectifs

- Analyser et préparer les données issues du trafic réseau IoT.
- Détecter les comportements anormaux et les activités suspectes.
- Entraîner et évaluer plusieurs modèles de Machine Learning.
- Comparer les performances de Random Forest et LightGBM.
- Analyser l'importance des caractéristiques réseau.
- Développer un tableau de bord interactif pour visualiser les résultats.

## 🧠 Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python | Développement et traitement des données |
| Pandas / NumPy | Manipulation des données |
| Scikit-learn | Machine Learning |
| Random Forest | Classification du trafic |
| LightGBM | Classification optimisée |
| Streamlit | Interface interactive |
| Plotly | Visualisation des résultats |
| Matplotlib | Graphiques et matrices de confusion |
| Git / GitHub | Gestion du code source |

## 📊 Dataset

Le projet utilise un sous-ensemble du dataset **CICIoT2023**, consacré à l'analyse du trafic réseau IoT.

Le périmètre actuel porte principalement sur la détection du trafic **DDoS-UDP_Flood**.

Les données passent par plusieurs étapes :
- Nettoyage et prétraitement.
- Vérification des valeurs manquantes.
- Suppression des doublons.
- Analyse des caractéristiques.
- Séparation des données d'entraînement et de test.

Les fichiers volumineux du dataset ne sont pas inclus dans ce dépôt GitHub.

## 🤖 Modèles de Machine Learning

Deux modèles sont utilisés :

### 1. Random Forest
Modèle d'apprentissage supervisé basé sur plusieurs arbres de décision. Il permet de classifier le trafic réseau en deux catégories :
- BENIGN : trafic normal.
- ATTACK : trafic suspect ou malveillant.

### 2. LightGBM
Algorithme de gradient boosting utilisé pour la classification du trafic réseau et la comparaison des performances avec Random Forest.

### Évaluation des modèles

Les modèles sont évalués à travers plusieurs indicateurs :

- Accuracy
- Precision
- Recall
- F1-score
- Temps d'entraînement
- Temps de prédiction
- Débit de traitement
- Matrices de confusion

## 📈 Tableau de bord interactif

Une interface développée avec Streamlit permet de :

- Charger des fichiers CSV contenant du trafic réseau.
- Effectuer des prédictions avec les modèles entraînés.
- Visualiser les résultats de classification.
- Consulter les statistiques de détection.
- Analyser les caractéristiques importantes.
- Comparer les performances des modèles.

## 🏗️ Architecture du projet

```text
IoT-Security-ML/
│
├── dashboard/
│   └── app.py
│
├── data/
│   └── (datasets non inclus dans GitHub)
│
├── logs/
│   ├── detection_history.csv
│   ├── feature_importance.png
│   └── matrices de confusion
│
├── models/
│   ├── random_forest.pkl
│   ├── lightgbm_group.pkl
│   ├── random_forest_group.pkl
│   ├── random_forest_importance.csv
│   └── lightgbm_importance.csv
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── detection.py
│   ├── compare_models.py
│   ├── feature_analysis.py
│   └── ...
│
├── verify_models.py
├── .gitignore
└── README.md
```

## ⚙️ Installation

### Prérequis

- Python 3.10 ou version compatible avec les dépendances du projet.
- Git.
- Visual Studio Code ou un autre éditeur Python.

### 1. Cloner le dépôt

```bash
git clone https://github.com/Mayssasmida/IoT-Security-ML.git
```

### 2. Accéder au projet

```bash
cd IoT-Security-ML
```

### 3. Créer un environnement virtuel

```bash
python -m venv .venv
```

### 4. Activer l'environnement

Sous Windows :

```powershell
.venv\Scripts\activate
```

### 5. Installer les dépendances

```bash
pip install -r logs/requirements.txt
```

## 🚀 Exécution du tableau de bord

Lancer l'application avec :

```bash
streamlit run dashboard/app.py
```

L'interface sera accessible depuis le navigateur à l'adresse locale affichée par Streamlit.

**Remarque :** Les modèles préentraînés sont fournis dans le dossier `models/`. Les datasets, exclus du dépôt, doivent être placés dans les emplacements attendus par les scripts si tu souhaites relancer le prétraitement ou l'entraînement.

## 📁 Résultats

Les résultats expérimentaux et les visualisations sont disponibles dans les dossiers `models/` et `logs/`.

Ils comprennent notamment :
- Les résultats de comparaison des modèles.
- Les matrices de confusion.
- L'analyse de l'importance des caractéristiques.
- Les résultats des tests sur des données non vues.
- Les résultats des benchmarks.

## 🔮 Perspectives d'amélioration

- Étendre la détection à d'autres catégories d'attaques IoT.
- Intégrer de nouvelles sources de données réseau.
- Étudier des méthodes de détection en temps réel.
- Optimiser les modèles pour les environnements IoT à ressources limitées.
- Renforcer les mécanismes de surveillance et d'alerte.

## 👩‍💻 Auteur

**Mayssa Ben Smida**

Étudiante en 2ème année Mastère Professionnel en Systèmes Embarqués & IoT.

GitHub : [@Mayssasmida](https://github.com/Mayssasmida)

---

⭐ *Projet académique portant sur la cybersécurité IoT et la détection des menaces par Machine Learning.*
