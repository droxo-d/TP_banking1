"""
TP Streamlit et Machine Learning : Bank Marketing
=================================================

Application web qui permet :
  - d'explorer le jeu de données Bank Marketing (page Données),
  - de faire des graphiques interactifs (page Visualisation),
  - d'entraîner 3 modèles de classification (page Apprentissage),
  - de les évaluer et les comparer (page Évaluation),
  - de prédire si un nouveau client va souscrire (page Prédiction).

Le code est organisé en 3 classes (exercice bonus, programmation orientée objet) :
  - BankDataset    : charger, décrire et préparer les données ;
  - DataVisualizer : construire les graphiques ;
  - BankModel      : entraîner, évaluer un modèle et prédire.

Lancer l'application :
    - dans un terminal, depuis ce dossier :  streamlit run app.py
    - ou avec le bouton Run de PyCharm : l'appli se relance automatiquement avec Streamlit.
"""

import os
import sys

# -----------------------------------------------------------------------------
# Lancement automatique avec "streamlit run"
# -----------------------------------------------------------------------------
# Une application Streamlit doit être lancée avec la commande "streamlit run app.py".
# Si on la lance comme un script Python normal (bouton Run vert de PyCharm, ou
# "python app.py"), Streamlit affiche plein d'avertissements "missing ScriptRunContext"
# et la page ne s'ouvre pas. Ce bloc détecte ce cas et relance correctement l'appli.
if __name__ == "__main__":
    from streamlit import runtime
    if not runtime.exists():
        from streamlit.web import cli as stcli
        sys.argv = ["streamlit", "run", os.path.abspath(__file__)]
        sys.exit(stcli.main())

import joblib

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


# =============================================================================
# Constantes
# =============================================================================

# Chemins construits à partir du dossier de app.py : l'appli trouve ses fichiers
# quel que soit le dossier depuis lequel on la lance.
DOSSIER_APP = os.path.dirname(os.path.abspath(__file__))
CHEMIN_DONNEES = os.path.join(DOSSIER_APP, "data", "bank-full.csv")
CHEMIN_MEILLEUR_MODELE = os.path.join(DOSSIER_APP, "models", "meilleur_modele.joblib")   # créé par entrainement_bank_full.ipynb

VARIABLES_NUMERIQUES = ["age", "balance"]
VARIABLES_CATEGORIELLES = ["job", "marital", "education", "housing", "loan"]
VARIABLES_EXPLICATIVES = VARIABLES_NUMERIQUES + VARIABLES_CATEGORIELLES
CIBLE = "y"

# Traductions pour l'affichage (les valeurs du fichier restent en anglais)
TRADUCTION_JOB = {
    "admin.": "Employé administratif", "blue-collar": "Ouvrier",
    "entrepreneur": "Entrepreneur", "housemaid": "Employé de maison",
    "management": "Cadre", "retired": "Retraité", "self-employed": "Indépendant",
    "services": "Services", "student": "Étudiant", "technician": "Technicien",
    "unemployed": "Sans emploi", "unknown": "Inconnu",
}
TRADUCTION_MARITAL = {"married": "Marié(e)", "single": "Célibataire", "divorced": "Divorcé(e)"}
TRADUCTION_EDUCATION = {"primary": "Primaire", "secondary": "Secondaire",
                        "tertiary": "Supérieur", "unknown": "Inconnu"}
TRADUCTION_OUI_NON = {"no": "Non", "yes": "Oui"}

NOMS_MODELES = ["Régression logistique", "Arbre de décision", "Forêt aléatoire"]


# =============================================================================
# Classe 1 : BankDataset (chargement, description, préparation)
# =============================================================================

class BankDataset:
    """Gère le jeu de données : chargement, statistiques et préparation pour le ML."""

    def __init__(self, source=CHEMIN_DONNEES):
        # source : un chemin de fichier OU un fichier envoyé avec st.file_uploader
        self._source = source
        self.df = None

    def load(self):
        """Lit le CSV. Attention : le séparateur est le point-virgule."""
        self.df = pd.read_csv(self._source, sep=";")
        return self.df

    def describe(self):
        """Renvoie les informations de base sur les données."""
        numeriques = [c for c in VARIABLES_EXPLICATIVES if pd.api.types.is_numeric_dtype(self.df[c])]
        categorielles = [c for c in VARIABLES_EXPLICATIVES if c not in numeriques]
        return {
            "nb_lignes": self.df.shape[0],
            "nb_colonnes": self.df.shape[1],
            "statistiques": self.df.describe(),
            "manquantes": self.df.isnull().sum(),
            "numeriques": numeriques,
            "categorielles": categorielles,
            "pct_souscription": (self.df[CIBLE] == "yes").mean() * 100,
        }

    def prepare(self, test_size=0.2, random_state=42):
        """Sélectionne les 7 variables, encode la cible en 0/1 et sépare train / test."""
        X = self.df[VARIABLES_EXPLICATIVES]
        y = self.df[CIBLE].map({"no": 0, "yes": 1})
        return train_test_split(X, y, test_size=test_size,
                                random_state=random_state, stratify=y)


# =============================================================================
# Classe 2 : DataVisualizer (graphiques Plotly)
# =============================================================================

class DataVisualizer:
    """Construit les graphiques de la page Visualisation."""

    def __init__(self, df):
        self.df = df.copy()
        # Version française de la cible, plus lisible dans les graphiques
        self.df["Souscription"] = self.df[CIBLE].map(TRADUCTION_OUI_NON)

    def pie(self):
        """(a) Distribution des souscriptions."""
        return px.pie(self.df, names="Souscription", hole=0.4,
                      title="Distribution des souscriptions",
                      color="Souscription",
                      color_discrete_map={"Non": "#5B8DEF", "Oui": "#6CC24A"})

    def histogram(self):
        """(b) Distribution de l'âge des clients."""
        return px.histogram(self.df, x="age", nbins=40,
                            title="Distribution de l'âge des clients",
                            labels={"age": "Âge", "count": "Nombre de clients"})

    def bar_taux_profession(self):
        """(c) Taux de souscription par profession (yes -> 1, no -> 0, puis moyenne)."""
        taux = (self.df.assign(souscrit=self.df[CIBLE].map({"no": 0, "yes": 1}))
                .groupby("job")["souscrit"].mean().mul(100)
                .sort_values(ascending=False).reset_index())
        taux["Profession"] = taux["job"].map(TRADUCTION_JOB)
        fig = px.bar(taux, x="Profession", y="souscrit",
                     title="Taux de souscription par profession",
                     labels={"souscrit": "Taux de souscription (%)"})
        return fig, taux

    def boxplot(self):
        """(d) Distribution du solde bancaire selon la souscription."""
        return px.box(self.df, x="Souscription", y="balance", color="Souscription",
                      title="Solde bancaire selon la souscription",
                      labels={"balance": "Solde bancaire (€)"},
                      color_discrete_map={"Non": "#5B8DEF", "Oui": "#6CC24A"})


# =============================================================================
# Classe 3 : BankModel (entraînement, prédiction, évaluation)
# =============================================================================

class BankModel:
    """Un modèle de classification complet : prétraitement + classifieur dans un Pipeline."""

    def __init__(self, nom, hyperparametre, equilibrer=False):
        self.nom = nom
        self.hyperparametre = hyperparametre
        self.equilibrer = equilibrer
        self._pipeline = self._construire_pipeline()
        self.resultats = None

    def _creer_classifieur(self):
        poids = "balanced" if self.equilibrer else None
        if self.nom == "Régression logistique":
            return LogisticRegression(C=self.hyperparametre, max_iter=1000, class_weight=poids)
        elif self.nom == "Arbre de décision":
            return DecisionTreeClassifier(max_depth=self.hyperparametre, random_state=42,
                                          class_weight=poids)
        else:
            return RandomForestClassifier(n_estimators=self.hyperparametre, random_state=42,
                                          n_jobs=-1, class_weight=poids)

    def _construire_pipeline(self):
        # Le prétraitement est dans le Pipeline : il est ajusté uniquement
        # sur les données d'entraînement au moment du fit (pas de fuite d'information).
        preprocesseur = ColumnTransformer(transformers=[
            ("num", StandardScaler(), VARIABLES_NUMERIQUES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), VARIABLES_CATEGORIELLES),
        ])
        return Pipeline(steps=[("preprocessing", preprocesseur),
                               ("modele", self._creer_classifieur())])

    def train(self, X_train, y_train):
        self._pipeline.fit(X_train, y_train)
        return self

    def predict(self, X):
        return self._pipeline.predict(X)

    def predict_proba(self, X):
        """Probabilité de souscription (classe 1) pour chaque client."""
        return self._pipeline.predict_proba(X)[:, 1]

    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        self.resultats = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1-score": f1_score(y_test, y_pred, zero_division=0),
            "matrice": confusion_matrix(y_test, y_pred),
        }
        return self.resultats

    def description(self):
        nom_param = {"Régression logistique": "C", "Arbre de décision": "max_depth",
                     "Forêt aléatoire": "n_estimators"}[self.nom]
        texte = f"{nom_param} = {self.hyperparametre}"
        return texte + (", équilibré" if self.equilibrer else "")


# =============================================================================
# Chargement des données (mis en cache : le fichier n'est lu qu'une seule fois)
# =============================================================================

@st.cache_data
def charger_donnees(source):
    return BankDataset(source).load()


# =============================================================================
# Configuration de la page et menu latéral
# =============================================================================

st.set_page_config(page_title="Bank Marketing – Machine Learning", page_icon="🏦", layout="wide")

# st.session_state conserve les données entre deux clics / changements de page
if "modeles" not in st.session_state:
    st.session_state["modeles"] = {}     # {nom du modèle: objet BankModel entraîné}

st.sidebar.title("Navigation")
page = st.sidebar.radio("Aller à", ["Accueil", "Données", "Visualisation",
                                    "Apprentissage", "Évaluation", "Prédiction"])

# Source des données : fichier par défaut, ou fichier envoyé par l'utilisateur
st.sidebar.markdown("---")
fichier_envoye = st.sidebar.file_uploader("Charger un autre fichier CSV (séparateur ;)", type="csv")
if fichier_envoye is not None:
    df = charger_donnees(fichier_envoye)
elif os.path.exists(CHEMIN_DONNEES):
    df = charger_donnees(CHEMIN_DONNEES)
else:
    st.error(f"Fichier introuvable : {CHEMIN_DONNEES}. Place bank-full.csv dans le dossier data, "
             "ou charge un fichier avec le bouton dans le menu à gauche.")
    st.stop()

dataset = BankDataset()
dataset.df = df
X_train, X_test, y_train, y_test = dataset.prepare()


# =============================================================================
# Page 1 : Accueil
# =============================================================================

if page == "Accueil":
    st.title("Bank Marketing – Machine Learning")
    st.header("Machine Learning Dashboard")
    st.markdown("---")
    st.subheader("Bienvenue")
    st.write("Application d'analyse et de prédiction des souscriptions bancaires. "
             "Une banque souhaite identifier les clients susceptibles de souscrire "
             "à un dépôt à terme. Utilise le menu à gauche pour naviguer entre les pages.")

    col1, col2 = st.columns(2)
    col1.metric("Clients", f"{len(df):,}".replace(",", " "))
    col2.metric("Variables retenues", len(VARIABLES_EXPLICATIVES) + 1)   # 7 explicatives + la cible

    st.markdown("""
    **Les pages :**
    - **Données** : aperçu, statistiques, valeurs manquantes, filtre sur l'âge.
    - **Visualisation** : 4 graphiques interactifs.
    - **Apprentissage** : choisir un modèle, régler son hyperparamètre et l'entraîner.
    - **Évaluation** : métriques, matrice de confusion et comparaison des modèles.
    - **Prédiction** : prédire la souscription d'un nouveau client.
    """)


# =============================================================================
# Page 2 : Données
# =============================================================================

elif page == "Données":
    st.title("Chargement et exploration des données")
    infos = dataset.describe()

    col1, col2, col3 = st.columns(3)
    col1.metric("Nombre de lignes", f"{infos['nb_lignes']:,}".replace(",", " "))
    col2.metric("Nombre de colonnes", infos["nb_colonnes"])
    col3.metric("Clients ayant souscrit", f"{infos['pct_souscription']:.1f} %")

    st.subheader("Les 10 premières observations")
    st.dataframe(df.head(10))

    st.subheader("Statistiques descriptives")
    st.dataframe(infos["statistiques"])

    st.subheader("Valeurs manquantes")
    manquantes = infos["manquantes"]
    if manquantes.sum() == 0:
        st.success("Aucune valeur manquante dans le jeu de données.")
    else:
        st.warning(f"{manquantes.sum()} valeurs manquantes au total.")
    st.dataframe(manquantes.rename("Valeurs manquantes"))

    st.subheader("Filtrer les clients par âge")
    age_min, age_max = int(df["age"].min()), int(df["age"].max())
    tranche = st.slider("Tranche d'âge", age_min, age_max, (age_min, age_max))
    df_filtre = df[(df["age"] >= tranche[0]) & (df["age"] <= tranche[1])]
    st.write(f"**{len(df_filtre)} clients** ont entre {tranche[0]} et {tranche[1]} ans.")
    st.dataframe(df_filtre.head(100))

    st.subheader("Réponses aux questions")
    nb_clients = f"{infos['nb_lignes']:,}".replace(",", " ")
    st.markdown(f"""
    - **Q1.** Le jeu de données contient **{nb_clients} clients**.
    - **Q2.** Variables numériques : **{', '.join(infos['numeriques'])}**.
      Variables catégorielles : **{', '.join(infos['categorielles'])}** (et la cible **y**).
    - **Q3.** **{infos['pct_souscription']:.2f} %** des clients ont souscrit.
    """)


# =============================================================================
# Page 3 : Visualisation
# =============================================================================

elif page == "Visualisation":
    st.title("Visualisation des données")
    viz = DataVisualizer(df)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(viz.pie())
    with col2:
        st.plotly_chart(viz.histogram())

    fig_taux, taux = viz.bar_taux_profession()
    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(fig_taux)
    with col4:
        st.plotly_chart(viz.boxplot())

    medianes = df.groupby(CIBLE)["balance"].median()
    moyennes = df.groupby(CIBLE)["balance"].mean()
    pct_non = (df[CIBLE] == "no").mean() * 100
    top3 = ", ".join(f"{r.Profession} ({r.souscrit:.1f} %)" for r in taux.head(3).itertuples())

    st.subheader("Réponses aux questions")
    st.markdown(f"""
    - **Q4.** La classe majoritaire est **« Non »** ({pct_non:.1f} % des clients) :
      les classes sont fortement déséquilibrées.
    - **Q5.** Les professions avec les taux de souscription les plus élevés : **{top3}**.
    - **Q6.** Oui : les souscripteurs ont en général un solde plus élevé
      (médiane **{medianes['yes']:.0f} €** contre **{medianes['no']:.0f} €** ;
      moyenne {moyennes['yes']:.0f} € contre {moyennes['no']:.0f} €).
      Mais les boîtes se chevauchent beaucoup : le solde seul ne suffit pas à prédire la souscription.
    """)


# =============================================================================
# Page 4 : Apprentissage
# =============================================================================

elif page == "Apprentissage":
    st.title("Apprentissage automatique")
    st.write(f"Données d'entraînement : **{len(X_train)} clients** (80 %). "
             f"Données de test : **{len(X_test)} clients** (20 %), mises de côté pour l'évaluation.")

    st.subheader("Configuration de l'apprentissage")
    nom = st.selectbox("Algorithme", NOMS_MODELES)

    if nom == "Régression logistique":
        hyper = st.select_slider("Paramètre de régularisation C",
                                 options=[0.01, 0.1, 1.0, 10.0, 100.0], value=1.0)
    elif nom == "Arbre de décision":
        hyper = st.slider("Profondeur maximale (max_depth)", 1, 30, 5)
    else:
        hyper = st.slider("Nombre d'arbres (n_estimators)", 10, 300, 100, step=10)

    equilibrer = st.checkbox("Équilibrer les classes (class_weight='balanced')", value=False,
                             help="Donne plus de poids aux souscripteurs, rares dans les données. "
                                  "Augmente fortement le recall, au prix de la precision.")

    if st.button("Lancer l'entraînement", type="primary"):
        with st.spinner(f"Entraînement de : {nom}..."):
            modele = BankModel(nom, hyper, equilibrer).train(X_train, y_train)
            modele.evaluate(X_test, y_test)
            st.session_state["modeles"][nom] = modele
        st.success(f"Modèle entraîné : {nom} ({modele.description()}). "
                   "Va sur la page Évaluation pour voir ses performances.")

    st.subheader("Modèles déjà entraînés")
    if st.session_state["modeles"]:
        for m in st.session_state["modeles"].values():
            st.write(f"- **{m.nom}** : {m.description()}")
        st.caption("Si tu ré-entraînes un modèle, il remplace la version précédente.")
    else:
        st.info("Aucun modèle entraîné pour l'instant.")


# =============================================================================
# Page 5 : Évaluation
# =============================================================================

elif page == "Évaluation":
    st.title("Évaluation des modèles")
    modeles = st.session_state["modeles"]

    if not modeles:
        st.warning("Aucun modèle entraîné. Va d'abord sur la page Apprentissage.")
        st.stop()

    st.write(f"Tous les modèles sont évalués sur le **même ensemble de test** ({len(X_test)} clients).")

    # Tableau de synthèse (Tableau 3 du TP)
    tableau = pd.DataFrame({
        f"{m.nom} ({m.description()})": {k: v for k, v in m.resultats.items() if k != "matrice"}
        for m in modeles.values()
    }).T.round(3)
    st.subheader("Synthèse des performances")
    st.dataframe(tableau)

    # Comparaison graphique
    tableau_long = tableau.reset_index(names="Modèle").melt(
        id_vars="Modèle", var_name="Métrique", value_name="Score")
    fig = px.bar(tableau_long, x="Modèle", y="Score", color="Métrique", barmode="group",
                 range_y=[0, 1], title="Comparaison des modèles")
    st.plotly_chart(fig)

    # Matrice de confusion du modèle choisi
    st.subheader("Matrice de confusion")
    choix = st.selectbox("Modèle", list(modeles.keys()))
    cm = modeles[choix].resultats["matrice"]
    fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                       x=["Non", "Oui"], y=["Non", "Oui"],
                       labels=dict(x="Classe prédite", y="Classe réelle", color="Nombre"),
                       title=f"Matrice de confusion : {choix}")
    st.plotly_chart(fig_cm)
    st.caption(f"Vrais négatifs : {cm[0, 0]} | Faux positifs : {cm[0, 1]} | "
               f"Faux négatifs : {cm[1, 0]} | Vrais positifs : {cm[1, 1]}")

    if len(modeles) == 3:
        st.subheader("Réponses aux questions")
        acc = tableau["Accuracy"].idxmax()
        f1 = tableau["F1-score"].idxmax()
        naive = (y_test == 0).mean()
        st.markdown(f"""
        - **Q8.** Meilleure accuracy : **{acc}** ({tableau.loc[acc, 'Accuracy']:.3f}).
        - **Q9.** Meilleur F1-score : **{f1}** ({tableau.loc[f1, 'F1-score']:.3f}).
        - **Q10.** Un modèle qui répond toujours « Non » obtient déjà **{naive:.3f}** d'accuracy,
          sans rien apprendre, car les classes sont déséquilibrées. L'accuracy ne dit donc pas
          si le modèle trouve les souscripteurs : il faut regarder le recall, la precision et le F1.
        - **Q11.** On retient le modèle au meilleur **F1-score** ({f1}), qui équilibre precision et recall.
          Pour la banque, rater un souscripteur coûte plus cher qu'un appel inutile :
          le recall est donc prioritaire.
        """)
    else:
        st.info("Entraîne les 3 modèles pour comparer et afficher les réponses aux questions Q8 à Q11.")


# =============================================================================
# Page 6 : Prédiction
# =============================================================================

elif page == "Prédiction":
    st.title("Prédiction bancaire")

    # Modèles disponibles : ceux entraînés dans l'appli + le meilleur modèle du notebook s'il existe
    modeles = dict(st.session_state["modeles"])
    NOM_MEILLEUR = "Meilleur modèle du notebook (forêt aléatoire optimisée)"
    if os.path.exists(CHEMIN_MEILLEUR_MODELE):
        modeles[NOM_MEILLEUR] = None   # chargé seulement s'il est choisi

    if not modeles:
        st.warning("Aucun modèle entraîné. Va d'abord sur la page Apprentissage.")
        st.stop()

    choix = st.selectbox("Modèle utilisé pour la prédiction", list(modeles.keys()))

    with st.form("formulaire_client"):
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Âge", min_value=18, max_value=100, value=35)
            marital = st.selectbox("Situation matrimoniale", list(TRADUCTION_MARITAL),
                                   format_func=TRADUCTION_MARITAL.get)
            balance = st.number_input("Solde bancaire (€)", value=2500, step=100)
            loan = st.selectbox("Prêt personnel", ["no", "yes"], format_func=TRADUCTION_OUI_NON.get)
        with col2:
            job = st.selectbox("Profession", list(TRADUCTION_JOB),
                               index=list(TRADUCTION_JOB).index("technician"),
                               format_func=TRADUCTION_JOB.get)
            education = st.selectbox("Niveau d'études", list(TRADUCTION_EDUCATION),
                                     index=list(TRADUCTION_EDUCATION).index("tertiary"),
                                     format_func=TRADUCTION_EDUCATION.get)
            housing = st.selectbox("Crédit immobilier", ["no", "yes"],
                                   format_func=TRADUCTION_OUI_NON.get)
        envoye = st.form_submit_button("Prédire la souscription")

    if envoye:
        # Un DataFrame d'une ligne, avec les mêmes colonnes que les données d'entraînement
        client = pd.DataFrame([{
            "age": age, "balance": balance, "job": job, "marital": marital,
            "education": education, "housing": housing, "loan": loan,
        }])[VARIABLES_EXPLICATIVES]

        if choix == NOM_MEILLEUR:
            # Pipeline scikit-learn sauvegardé avec joblib dans le notebook
            try:
                pipeline = joblib.load(CHEMIN_MEILLEUR_MODELE)
            except Exception as erreur:
                st.error("Impossible de charger models/meilleur_modele.joblib. Ré-exécute le notebook "
                         f"entrainement_bank_full.ipynb pour le recréer. Détail : {erreur}")
                st.stop()
            classe = int(pipeline.predict(client)[0])
            proba = float(pipeline.predict_proba(client)[0, 1])
        else:
            modele = modeles[choix]
            classe = int(modele.predict(client)[0])
            proba = float(modele.predict_proba(client)[0])

        st.markdown("---")
        if classe == 1:
            st.success("Souscription : **Oui**")
        else:
            st.error("Souscription : **Non**")
        st.metric("Probabilité estimée de souscription", f"{proba * 100:.1f} %")
        st.progress(proba)
