# TP Streamlit et Machine Learning : Bank Marketing

Application web d'analyse et de prédiction des souscriptions bancaires (dépôt à terme),
à partir du jeu de données *Bank Marketing* (UCI Machine Learning Repository).

## Structure du projet

```
TP streamlit/
|-- app.py                               # l'application Streamlit
|-- data/
|   |-- bank-full.csv                    # 45 211 clients (utilisé par l'application)
|   `-- bank.csv                         # échantillon de 4 521 clients
|-- models/                              # modèle final sauvegardé par le notebook
|-- TP_Bank_Marketing.ipynb              # notebook complet : exploration, expériences, choix du modèle, Q1 à Q11
|-- archives/                            # anciens notebooks de travail
|-- requirements.txt
`-- README.md
```

## Installation

```
pip install -r requirements.txt
```

## Lancer l'application

Depuis le dossier `TP streamlit` :

```
streamlit run app.py
```

L'application s'ouvre dans le navigateur (http://localhost:8501).

## Pages

| Page | Contenu |
|---|---|
| Accueil | Titre, message de bienvenue, nombre de clients et de variables |
| Données | 10 premières lignes, dimensions, statistiques, valeurs manquantes, filtre sur l'âge, Q1 à Q3 |
| Visualisation | Répartition des souscriptions, âge, taux par profession, solde selon la souscription, Q4 à Q6 |
| Apprentissage | Choix du modèle, réglage de son hyperparamètre (C, max_depth, n_estimators), entraînement |
| Évaluation | Accuracy, precision, recall, F1, matrice de confusion, comparaison des modèles, Q8 à Q11 |
| Prédiction | Formulaire client, classe prédite et probabilité de souscription |

## Organisation du code (bonus orienté objet)

- `BankDataset` : `load()`, `describe()`, `prepare()`
- `DataVisualizer` : `pie()`, `histogram()`, `bar_taux_profession()`, `boxplot()`
- `BankModel` : `train()`, `predict()`, `predict_proba()`, `evaluate()`

Les modèles entraînés sont conservés dans `st.session_state` pendant la navigation.
