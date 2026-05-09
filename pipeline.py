# ╔══════════════════════════════════════════════════════════════════╗
# ║           PIPELINE AUTOMATISÉ — Parapharmacie BI                ║
# ║   Classification | Régression | Segmentation | Recommandation   ║
# ║   + MLflow Experiment Tracking                                   ║
# ╚══════════════════════════════════════════════════════════════════╝

import os
import sys
import warnings
import numpy as np
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from sqlalchemy import create_engine
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    mean_squared_error, mean_absolute_error, r2_score,
    silhouette_score
)

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

# Chemin de sauvegarde des modèles
SAVE_PATH = r'C:\Users\MSI-PC\Desktop\parapharmacie_app\models'

# Connexion SQL Server
SERVER   = 'DESKTOP-1VPM80Q\\SQLSERVERINSTANC'
DATABASE = 'DW_parapharmacie'

# MLflow : dossier local où les runs seront stockés
MLFLOW_TRACKING_URI = './mlruns'
EXPERIMENT_NAME     = 'Parapharmacie_BI'

# Paramètres des modèles — RUN 1 (changer pour le RUN 2)
N_ESTIMATORS = 200    # Changer à 200 pour le Run 2
MAX_DEPTH    = 15     # Changer à 15  pour le Run 2
N_CLUSTERS   = 3      # Nombre de segments KMeans

os.makedirs(SAVE_PATH, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# ÉTAPE 1 — CHARGEMENT DES DONNÉES
# ─────────────────────────────────────────────────────────────────────────────

def load_data():
    print("\n" + "="*60)
    print("ÉTAPE 1 — CHARGEMENT DES DONNÉES")
    print("="*60)

    engine = create_engine(
        f'mssql+pyodbc://{SERVER}/{DATABASE}'
        '?driver=ODBC+Driver+17+for+SQL+Server'
        '&trusted_connection=yes'
    )

    fact_vente  = pd.read_sql("SELECT * FROM [dbo].[Fact_Vente]", engine)
    dim_produit = pd.read_sql("SELECT * FROM [dbo].[Dim_produit]", engine)
    fact_qualit = pd.read_sql("SELECT * FROM [dbo].[Fact_QualitProduit]", engine)

    print(f"✅ Fact_Vente         : {fact_vente.shape[0]} lignes")
    print(f"✅ Dim_produit        : {dim_produit.shape[0]} lignes")
    print(f"✅ Fact_QualitProduit : {fact_qualit.shape[0]} lignes")

    return fact_vente, dim_produit, fact_qualit

# ─────────────────────────────────────────────────────────────────────────────
# ÉTAPE 2 — PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def preprocess(fact_vente, dim_produit, fact_qualit):
    print("\n" + "="*60)
    print("ÉTAPE 2 — PREPROCESSING")
    print("="*60)

    # --- Merge des 3 tables ---
    produit_ids = sorted(dim_produit['id_produit'].unique())
    qualit_ids  = sorted(fact_qualit['id_fait'].unique())
    mapping     = {pid: qualit_ids[i % len(qualit_ids)]
                   for i, pid in enumerate(produit_ids)}

    dim_produit['id_fait_mapped'] = dim_produit['id_produit'].map(mapping)

    qualit_enrichi = dim_produit.merge(
        fact_qualit[['id_fait', 'note', 'risk_score', 'id_risque', 'id_avis']],
        left_on='id_fait_mapped', right_on='id_fait', how='left'
    )

    df = fact_vente.merge(
        qualit_enrichi[['id_produit', 'nom_produit', 'id_categorie',
                         'id_marque', 'note', 'risk_score', 'id_risque', 'id_avis']],
        on='id_produit', how='left'
    )
    print(f"✅ Merge terminé — Shape : {df.shape}")

    # --- Valeurs manquantes ---
    for col in df.select_dtypes(include=np.number).columns:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)

    for col in df.select_dtypes(include='object').columns:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0], inplace=True)

    print(f"✅ Valeurs manquantes traitées — Nulls restants : {df.isnull().sum().sum()}")

    # --- Outliers (clip IQR) ---
    cols_clip = [c for c in ['PrixTotalTtc', 'Quantity', 'PrixHt', 'note'] if c in df.columns]
    for col in cols_clip:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        df[col] = df[col].clip(Q1 - 1.5*(Q3-Q1), Q3 + 1.5*(Q3-Q1))

    print(f"✅ Outliers traités (IQR clip)")

    # --- Feature Engineering ---
    df['qualite_score'] = (df['note'] * 2) - df['risk_score']
    print(f"✅ Feature 'qualite_score' créée")

    # --- Encodage ---
    df_encoded = df.copy()
    le = LabelEncoder()
    for col in df_encoded.select_dtypes(include='object').columns:
        if col != 'nom_produit':
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))

    # --- Sauvegarde CSV ---
    df_encoded.to_csv('data_ml.csv', index=False)
    print(f"✅ CSV sauvegardé — Shape : {df_encoded.shape}")

    return df, df_encoded

# ─────────────────────────────────────────────────────────────────────────────
# ÉTAPE 3 — CLASSIFICATION
# ─────────────────────────────────────────────────────────────────────────────

def train_classification(df_encoded):
    print("\n" + "="*60)
    print("ÉTAPE 3 — CLASSIFICATION (Random Forest)")
    print("="*60)

    df_model = df_encoded.copy()
    df_model['risk_category'] = df_model['risk_score'].apply(
        lambda s: 0 if s <= 1 else (1 if s <= 3 else 2))

    drop_cols = ['risk_category', 'risk_score', 'note', 'qualite_score',
                 'id_risque', 'id_avis', 'id_fait', 'PaymentDate', 'nom_produit']

    X = df_model.drop(columns=[c for c in drop_cols if c in df_model.columns])
    X = X.select_dtypes(include=np.number).fillna(X.median())
    y = df_model['risk_category']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=f"Classification_RF_n{N_ESTIMATORS}_depth{MAX_DEPTH}"):
        model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            max_depth=MAX_DEPTH,
            class_weight='balanced',
            random_state=42
        )
        model.fit(X_train_s, y_train)
        y_pred = model.predict(X_test_s)

        acc   = accuracy_score(y_test, y_pred)
        f1    = f1_score(y_test, y_pred, average='weighted')
        prec  = precision_score(y_test, y_pred, average='weighted')
        rec   = recall_score(y_test, y_pred, average='weighted')

        # MLflow logging
        mlflow.log_param("model",        "RandomForestClassifier")
        mlflow.log_param("n_estimators", N_ESTIMATORS)
        mlflow.log_param("max_depth",    MAX_DEPTH)
        mlflow.log_param("n_features",   X.shape[1])
        mlflow.log_metric("accuracy",    acc)
        mlflow.log_metric("f1_weighted", f1)
        mlflow.log_metric("precision",   prec)
        mlflow.log_metric("recall",      rec)
        mlflow.sklearn.log_model(model, "classification_model")

        print(f"  Accuracy  : {acc:.4f}")
        print(f"  F1 Score  : {f1:.4f}")
        print(f"  Precision : {prec:.4f}")
        print(f"  Recall    : {rec:.4f}")

    # Sauvegarde locale
    joblib.dump(model,  os.path.join(SAVE_PATH, 'classification_model.pkl'))
    joblib.dump(scaler, os.path.join(SAVE_PATH, 'scaler_class.pkl'))
    print(f"✅ Classification sauvegardée → {SAVE_PATH}")

    return model, scaler, X.columns.tolist()

# ─────────────────────────────────────────────────────────────────────────────
# ÉTAPE 4 — RÉGRESSION
# ─────────────────────────────────────────────────────────────────────────────

def train_regression(df_encoded):
    print("\n" + "="*60)
    print("ÉTAPE 4 — RÉGRESSION (Random Forest Regressor)")
    print("="*60)

    features_reg = [f for f in ['PrixHt', 'Quantity', 'Tva', 'id_categorie', 'id_marque']
                    if f in df_encoded.columns]
    target_reg   = 'PrixTotalTtc'

    X_reg = df_encoded[features_reg].fillna(df_encoded[features_reg].median())
    y_reg = df_encoded[target_reg]

    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train_r)
    X_test_s  = scaler.transform(X_test_r)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=f"Regression_RF_n{N_ESTIMATORS}_depth{MAX_DEPTH}"):
        model = RandomForestRegressor(
            n_estimators=N_ESTIMATORS,
            max_depth=MAX_DEPTH,
            random_state=42
        )
        model.fit(X_train_s, y_train_r)
        y_pred = model.predict(X_test_s)

        rmse = np.sqrt(mean_squared_error(y_test_r, y_pred))
        mae  = mean_absolute_error(y_test_r, y_pred)
        r2   = r2_score(y_test_r, y_pred)

        # MLflow logging
        mlflow.log_param("model",        "RandomForestRegressor")
        mlflow.log_param("n_estimators", N_ESTIMATORS)
        mlflow.log_param("max_depth",    MAX_DEPTH)
        mlflow.log_param("features",     str(features_reg))
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae",  mae)
        mlflow.log_metric("r2",   r2)
        mlflow.sklearn.log_model(model, "regression_model")

        print(f"  RMSE : {rmse:.4f}")
        print(f"  MAE  : {mae:.4f}")
        print(f"  R²   : {r2:.4f}")

    # Sauvegarde locale
    joblib.dump(model,  os.path.join(SAVE_PATH, 'regression_model.pkl'))
    joblib.dump(scaler, os.path.join(SAVE_PATH, 'scaler_reg.pkl'))
    print(f"✅ Régression sauvegardée → {SAVE_PATH}")

    return model, scaler, features_reg

# ─────────────────────────────────────────────────────────────────────────────
# ÉTAPE 5 — SEGMENTATION (KMeans)
# ─────────────────────────────────────────────────────────────────────────────

def train_segmentation(df):
    print("\n" + "="*60)
    print("ÉTAPE 5 — SEGMENTATION (KMeans)")
    print("="*60)

    # Agrégation par produit
    df_cluster = df.groupby('id_produit').agg(
        nb_ventes     = ('id_fact',       'count'),
        prix_moyen    = ('PrixHt',        'mean'),
        marge_moyenne = ('PrixTotalTtc',  'mean'),
        note_moyenne  = ('note',          'mean'),
        risk_score    = ('risk_score',    'mean'),
        qualite_score = ('qualite_score', 'mean')
    ).reset_index()
    df_cluster.fillna(df_cluster.median(numeric_only=True), inplace=True)

    features_cl = ['nb_ventes', 'prix_moyen', 'marge_moyenne',
                   'note_moyenne', 'risk_score', 'qualite_score']
    X_cl = df_cluster[features_cl]

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X_cl)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=f"Segmentation_KMeans_k{N_CLUSTERS}"):
        model = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
        model.fit(X_scaled)

        labels     = model.labels_
        silhouette = silhouette_score(X_scaled, labels)
        inertia    = model.inertia_

        # MLflow logging
        mlflow.log_param("model",      "KMeans")
        mlflow.log_param("n_clusters", N_CLUSTERS)
        mlflow.log_param("n_produits", X_cl.shape[0])
        mlflow.log_metric("silhouette_score", silhouette)
        mlflow.log_metric("inertia",          inertia)
        mlflow.sklearn.log_model(model, "segmentation_model")

        print(f"  Silhouette Score : {silhouette:.4f}")
        print(f"  Inertie          : {inertia:.2f}")
        dist = pd.Series(labels).value_counts().sort_index()
        for k, v in dist.items():
            print(f"  Cluster {k} → {v} produits")

    # Sauvegarde locale
    joblib.dump(model,  os.path.join(SAVE_PATH, 'segmentation_model.pkl'))
    joblib.dump(scaler, os.path.join(SAVE_PATH, 'scaler_seg.pkl'))
    print(f"✅ Segmentation sauvegardée → {SAVE_PATH}")

    return model, scaler, features_cl

# ─────────────────────────────────────────────────────────────────────────────
# ÉTAPE 6 — RECOMMANDATION (TF-IDF)
# ─────────────────────────────────────────────────────────────────────────────

def train_recommandation(df):
    print("\n" + "="*60)
    print("ÉTAPE 6 — RECOMMANDATION (TF-IDF + Cosinus)")
    print("="*60)

    df_r = df.copy()
    df_r['nom_produit'] = (
        df_r['nom_produit']
        .fillna('INCONNU')
        .astype(str)
        .str.encode('utf-8', errors='ignore')
        .str.decode('utf-8')
        .str.strip()
    )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="Recommandation_TFIDF"):
        tfidf        = TfidfVectorizer(analyzer='word', ngram_range=(1, 2))
        tfidf_matrix = tfidf.fit_transform(df_r['nom_produit'])

        # MLflow logging
        mlflow.log_param("model",       "TF-IDF + Cosine Similarity")
        mlflow.log_param("ngram_range", "(1,2)")
        mlflow.log_param("analyzer",    "word")
        mlflow.log_metric("nb_produits", tfidf_matrix.shape[0])
        mlflow.log_metric("vocab_size",  len(tfidf.vocabulary_))

        print(f"  Produits indexés   : {tfidf_matrix.shape[0]}")
        print(f"  Taille vocabulaire : {len(tfidf.vocabulary_)}")

    # Sauvegarde locale
    joblib.dump(tfidf,        os.path.join(SAVE_PATH, 'tfidf_vectorizer.pkl'))
    joblib.dump(tfidf_matrix, os.path.join(SAVE_PATH, 'tfidf_matrix.pkl'))
    joblib.dump(df_r,         os.path.join(SAVE_PATH, 'df_recommandation.pkl'))
    print(f"✅ Recommandation sauvegardée → {SAVE_PATH}")

    return tfidf, tfidf_matrix, df_r

# ─────────────────────────────────────────────────────────────────────────────
# MAIN — LANCEMENT DU PIPELINE COMPLET
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("\n" + "█"*60)
    print("█   PIPELINE PARAPHARMACIE — DÉMARRAGE                    █")
    print(f"█   n_estimators={N_ESTIMATORS} | max_depth={MAX_DEPTH} | k={N_CLUSTERS}                      █")
    print("█"*60)

    # 1. Chargement
    fact_vente, dim_produit, fact_qualit = load_data()

    # 2. Preprocessing
    df, df_encoded = preprocess(fact_vente, dim_produit, fact_qualit)

    # 3. Classification
    clf_model, clf_scaler, clf_features = train_classification(df_encoded)

    # 4. Régression
    reg_model, reg_scaler, reg_features = train_regression(df_encoded)

    # 5. Segmentation
    seg_model, seg_scaler, seg_features = train_segmentation(df)

    # 6. Recommandation
    tfidf, tfidf_matrix, df_r = train_recommandation(df)

    print("\n" + "█"*60)
    print("█   PIPELINE TERMINÉ AVEC SUCCÈS ✅                       █")
    print("█   Lance : mlflow ui  →  http://localhost:5000            █")
    print("█"*60)
    print(f"\nModèles sauvegardés dans : {SAVE_PATH}")
    print("\nFichiers créés :")
    for f in os.listdir(SAVE_PATH):
        if f.endswith('.pkl'):
            print(f"  ✅ {f}")
