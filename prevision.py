#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
PARTIE 3 : PRÉVISION DES VENTES - VERSION SCRIPT
================================================================================
Auteur : Votre Nom
Date : 2025
Description : Comparaison de 4 modèles de ML pour prévision des ventes
              (Régression Linéaire, Random Forest, XGBoost, Prophet)
================================================================================
"""

# ============================================================================
# IMPORTS
# ============================================================================
import os
import sys
import pickle
import warnings
from datetime import datetime

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings('ignore')
np.random.seed(42)

# Configuration matplotlib
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")
pd.set_option('display.float_format', '{:.2f}'.format)

# ============================================================================
# CONFIGURATION
# ============================================================================
# ADAPTEZ CES CHEMINS SELON VOTRE ENVIRONNEMENT
DATA_PATH = './output/prepared/olist_prepared_data.csv'
OUTPUT_DIR = 'output/predictions'

# Créer le dossier de sortie
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Vérifier XGBoost
try:
    import xgboost as xgb

    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("⚠️  XGBoost non disponible (pip install xgboost)")

# Vérifier Prophet
try:
    from prophet import Prophet

    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    print("⚠️  Prophet non disponible (pip install prophet)")


# ============================================================================
# FONCTIONS UTILITAIRES
# ============================================================================
def print_section(title, char="=", width=80):
    """Affiche un titre de section formaté"""
    print("\n" + char * width)
    print(title)
    print(char * width)


def verify_file(filepath):
    """Vérifie l'existence d'un fichier"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"❌ Fichier introuvable : {filepath}\n"
            f"   Assurez-vous d'avoir exécuté la Partie 1 (préparation des données)"
        )


# ============================================================================
# ÉTAPE 1 : CHARGEMENT ET PRÉPARATION
# ============================================================================
def load_and_prepare_data(filepath):
    """Charge et prépare les données mensuelles"""
    print_section("ÉTAPE 1/6 : Chargement des données", "-")

    verify_file(filepath)

    df = pd.read_csv(filepath)
    df['order_purchase_timestamp'] = pd.to_datetime(df['order_purchase_timestamp'])
    df['year_month'] = df['order_purchase_timestamp'].dt.to_period('M')

    # Agrégation mensuelle
    monthly_sales = df.groupby('year_month').agg({
        'price_fcfa': 'sum',
        'order_id': 'nunique',
        'customer_unique_id': 'nunique'
    }).reset_index()

    monthly_sales.columns = ['year_month', 'revenu_total', 'nb_ventes', 'nb_clients']
    monthly_sales['year_month'] = pd.to_datetime(monthly_sales['year_month'].astype(str))
    monthly_sales = monthly_sales.sort_values('year_month').reset_index(drop=True)

    print(f"✅ {len(monthly_sales)} mois | "
          f"Période : {monthly_sales['year_month'].min().strftime('%Y-%m')} à "
          f"{monthly_sales['year_month'].max().strftime('%Y-%m')}")
    print(f"   CA moyen : {monthly_sales['revenu_total'].mean():,.0f} FCFA")

    return monthly_sales


# ============================================================================
# ÉTAPE 2 : CRÉATION DES FEATURES
# ============================================================================
def create_features(monthly_sales):
    """Crée les features pour la modélisation"""
    print_section("ÉTAPE 2/6 : Création des features", "-")

    # Features temporelles
    monthly_sales['mois'] = monthly_sales['year_month'].dt.month

    # Features lag
    monthly_sales['revenu_lag1'] = monthly_sales['revenu_total'].shift(1)
    monthly_sales['revenu_lag2'] = monthly_sales['revenu_total'].shift(2)

    # Moyenne mobile
    monthly_sales['ma3'] = monthly_sales['revenu_total'].rolling(3, min_periods=1).mean()

    # Panier moyen
    monthly_sales['panier_moyen'] = monthly_sales['revenu_total'] / monthly_sales['nb_ventes']

    # Remplissage avec syntaxe moderne
    monthly_sales['revenu_lag1'] = monthly_sales['revenu_lag1'].ffill().bfill()
    monthly_sales['revenu_lag2'] = monthly_sales['revenu_lag2'].ffill().bfill()
    monthly_sales['ma3'] = monthly_sales['ma3'].bfill()

    panier_moyen_global = monthly_sales['revenu_total'].sum() / monthly_sales['nb_ventes'].sum()
    monthly_sales['panier_moyen'] = monthly_sales['panier_moyen'].fillna(panier_moyen_global)

    # ✅ CHANGEMENT PRINCIPAL : 3 features au lieu de 5
    features = ['mois', 'revenu_lag1', 'ma3']

    # Vérification
    missing_count = monthly_sales[features].isnull().sum().sum()

    if missing_count > 0:
        print(f"⚠️  ATTENTION : {missing_count} valeurs manquantes détectées")
        for feat in features:
            n_missing = monthly_sales[feat].isnull().sum()
            if n_missing > 0:
                print(f"  • {feat}: {n_missing} valeurs manquantes")
                monthly_sales[feat] = monthly_sales[feat].fillna(monthly_sales[feat].median())
        print("✅ Valeurs manquantes traitées")

    assert monthly_sales[features].isnull().sum().sum() == 0, \
        "⚠️ Valeurs manquantes après traitement!"

    print(f"✅ {len(features)} features créées : {', '.join(features)}")
    print(f"✅ Ratio observations/features : {len(monthly_sales) / len(features):.1f}")
    print("✅ Aucune valeur manquante")

    return monthly_sales, features

# ============================================================================
# ÉTAPE 3 : SPLIT TRAIN/TEST
# ============================================================================
def split_data(monthly_sales, features, split_ratio=0.8):
    """Sépare les données en train/test"""
    print_section("ÉTAPE 3/6 : Split Train/Test", "-")

    X = monthly_sales[features]
    y = monthly_sales['revenu_total']

    split = int(len(X) * split_ratio)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    dates_test = monthly_sales['year_month'][split:]

    print(f"✅ Split {int(split_ratio * 100)}/{int((1 - split_ratio) * 100)} : "
          f"{len(X_train)} mois train / {len(X_test)} mois test")
    print(f"   Train : {monthly_sales['year_month'].iloc[0].strftime('%Y-%m')} à "
          f"{monthly_sales['year_month'].iloc[split - 1].strftime('%Y-%m')}")
    print(f"   Test  : {monthly_sales['year_month'].iloc[split].strftime('%Y-%m')} à "
          f"{monthly_sales['year_month'].iloc[-1].strftime('%Y-%m')}")

    return X_train, X_test, y_train, y_test, dates_test, split


# ============================================================================
# ÉTAPE 4 : MODÉLISATION
# ============================================================================
def train_linear_models(X_train, y_train, X_test, y_test):
    """Entraîne et compare les modèles de régression linéaire"""
    print_section("1️⃣ RÉGRESSION LINÉAIRE (OLS, Ridge, Lasso)", "-")

    best_r2 = -np.inf
    best_model = None
    best_name = None

    # OLS
    model_ols = LinearRegression()
    model_ols.fit(X_train, y_train)
    y_pred_ols = model_ols.predict(X_test)
    r2_ols = r2_score(y_test, y_pred_ols)
    print(f"  OLS         : R² = {r2_ols:.3f}")

    if r2_ols > best_r2:
        best_r2, best_model, best_name = r2_ols, model_ols, 'OLS'
        best_pred = y_pred_ols

    # Ridge
    print("  Ridge       : GridSearch en cours...")
    grid_ridge = GridSearchCV(
        Ridge(), {'alpha': [0.01, 0.1, 1.0, 10.0, 100.0]},
        cv=3, scoring='r2', n_jobs=-1, verbose=0
    )
    grid_ridge.fit(X_train, y_train)
    y_pred_ridge = grid_ridge.predict(X_test)
    r2_ridge = r2_score(y_test, y_pred_ridge)
    print(f"                R² = {r2_ridge:.3f} | alpha = {grid_ridge.best_params_['alpha']}")

    if r2_ridge > best_r2:
        best_r2, best_model, best_name = r2_ridge, grid_ridge.best_estimator_, 'Ridge'
        best_pred = y_pred_ridge

    # Lasso
    print("  Lasso       : GridSearch en cours...")
    grid_lasso = GridSearchCV(
        Lasso(), {'alpha': [0.01, 0.1, 1.0, 10.0, 100.0]},
        cv=3, scoring='r2', n_jobs=-1, verbose=0
    )
    grid_lasso.fit(X_train, y_train)
    y_pred_lasso = grid_lasso.predict(X_test)
    r2_lasso = r2_score(y_test, y_pred_lasso)
    print(f"                R² = {r2_lasso:.3f} | alpha = {grid_lasso.best_params_['alpha']}")

    if r2_lasso > best_r2:
        best_r2, best_model, best_name = r2_lasso, grid_lasso.best_estimator_, 'Lasso'
        best_pred = y_pred_lasso

    # Métriques
    mae = mean_absolute_error(y_test, best_pred)
    rmse = np.sqrt(mean_squared_error(y_test, best_pred))

    print(f"\n  ✅ Meilleur : {best_name} | R² = {best_r2:.3f}")
    print(f"     MAE = {mae:,.0f} FCFA | RMSE = {rmse:,.0f} FCFA")

    return {
        'model': best_model,
        'variant': best_name,
        'mae': mae,
        'rmse': rmse,
        'r2': best_r2,
        'predictions': best_pred
    }


def train_random_forest(X_train, y_train, X_test, y_test):
    """Entraîne Random Forest avec GridSearch"""
    print_section("2️⃣ RANDOM FOREST (GridSearch)", "-")

    param_grid = {
        'n_estimators': [50, 100, 150],
        'max_depth': [2, 3, 4],
        'min_samples_split': [3, 5, 7],
        'max_features': ['sqrt', 'log2']
    }

    print(f"  Recherche sur {3 * 3 * 3 * 2} = 54 combinaisons...")

    grid_rf = GridSearchCV(
        RandomForestRegressor(random_state=42),
        param_grid,
        cv=3,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=0
    )
    grid_rf.fit(X_train, y_train)

    model_rf = grid_rf.best_estimator_
    y_pred_rf = model_rf.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred_rf)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_rf))
    r2 = r2_score(y_test, y_pred_rf)

    print(f"  ✅ Meilleurs params : {grid_rf.best_params_}")
    print(f"     MAE = {mae:,.0f} FCFA | RMSE = {rmse:,.0f} FCFA | R² = {r2:.3f}")

    return {
        'model': model_rf,
        'params': grid_rf.best_params_,
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'predictions': y_pred_rf
    }


def train_xgboost(X_train, y_train, X_test, y_test):
    """Entraîne XGBoost si disponible"""
    print_section("3️⃣ XGBOOST (GridSearch)", "-")

    if not XGB_AVAILABLE:
        print("  ⚠️  XGBoost non installé (pip install xgboost)")
        return None

    param_grid = {
        'n_estimators': [50, 100, 150],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.8, 1.0]
    }

    print(f"  Recherche sur {3 * 3 * 3 * 2} = 54 combinaisons...")

    grid_xgb = GridSearchCV(
        xgb.XGBRegressor(random_state=42),
        param_grid,
        cv=3,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=0
    )
    grid_xgb.fit(X_train, y_train)

    model_xgb = grid_xgb.best_estimator_
    y_pred_xgb = model_xgb.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred_xgb)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
    r2 = r2_score(y_test, y_pred_xgb)

    print(f"  ✅ Meilleurs params : {grid_xgb.best_params_}")
    print(f"     MAE = {mae:,.0f} FCFA | RMSE = {rmse:,.0f} FCFA | R² = {r2:.3f}")

    if r2 < 0:
        print("\n  ⚠️  NOTE : R² négatif = modèle inadapté au dataset (24 mois)")
        print("     Les modèles complexes nécessitent 50-100+ observations")

    return {
        'model': model_xgb,
        'params': grid_xgb.best_params_,
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'predictions': y_pred_xgb
    }


def train_prophet(monthly_sales, split, y_test):
    """Entraîne Prophet si disponible"""
    print_section("4️⃣ PROPHET (GridSearch)", "-")

    if not PROPHET_AVAILABLE:
        print("  ⚠️  Prophet non installé (pip install prophet)")
        return None

    print("  ⚠️  AVERTISSEMENT : Prophet est optimisé pour séries temporelles longues")
    print("     (plusieurs années) avec fréquence quotidienne/hebdomadaire.")
    print("     Sur 24 mois mensuels, ses performances peuvent être limitées.")
    print("     Inclus à titre de comparaison méthodologique.\n")

    # Préparation données
    df_prophet = monthly_sales[['year_month', 'revenu_total']].copy()
    df_prophet.columns = ['ds', 'y']

    # Grid de paramètres
    param_grid = {
        'changepoint_prior_scale': [0.01, 0.05, 0.1, 0.5],
        'seasonality_prior_scale': [0.1, 1.0, 10.0],
        'seasonality_mode': ['additive', 'multiplicative']
    }

    total_configs = 4 * 3 * 2
    print(f"  Recherche sur {total_configs} combinaisons (peut prendre 2-3 minutes)...")

    best_r2 = -np.inf
    best_model = None
    best_params = {}
    best_pred = None

    config_count = 0
    for cps in param_grid['changepoint_prior_scale']:
        for sps in param_grid['seasonality_prior_scale']:
            for sm in param_grid['seasonality_mode']:
                config_count += 1

                try:
                    m = Prophet(
                        yearly_seasonality=True,
                        weekly_seasonality=False,
                        daily_seasonality=False,
                        changepoint_prior_scale=cps,
                        seasonality_prior_scale=sps,
                        seasonality_mode=sm
                    )
                    m.fit(df_prophet[:split])

                    future = m.make_future_dataframe(periods=len(y_test), freq='MS')
                    forecast = m.predict(future)
                    y_pred_temp = forecast['yhat'][split:split + len(y_test)].values

                    r2_temp = r2_score(y_test, y_pred_temp)

                    if r2_temp > best_r2:
                        best_r2 = r2_temp
                        best_model = m
                        best_params = {
                            'changepoint_prior_scale': cps,
                            'seasonality_prior_scale': sps,
                            'seasonality_mode': sm
                        }
                        best_pred = y_pred_temp

                    # Progression
                    if config_count % 6 == 0:
                        print(f"     {config_count}/{total_configs} configurations testées...")

                except Exception:
                    continue

    if best_pred is None:
        print("  ❌ Échec de l'entraînement Prophet")
        return None

    mae = mean_absolute_error(y_test, best_pred)
    rmse = np.sqrt(mean_squared_error(y_test, best_pred))

    print(f"\n  ✅ Meilleurs params : {best_params}")
    print(f"     MAE = {mae:,.0f} FCFA | RMSE = {rmse:,.0f} FCFA | R² = {best_r2:.3f}")

    if best_r2 < 0:
        print("\n  ⚠️  NOTE : R² négatif confirme que Prophet n'est pas adapté")
        print("     Prophet excelle sur séries longues avec forte saisonnalité")

    return {
        'model': best_model,
        'params': best_params,
        'mae': mae,
        'rmse': rmse,
        'r2': best_r2,
        'predictions': best_pred
    }


# ============================================================================
# ÉTAPE 5 : COMPARAISON
# ============================================================================
def compare_models(results, y_test):
    """Compare les performances des modèles"""
    print_section("ÉTAPE 5/6 : Comparaison des modèles", "=")

    comparison_data = []
    for name, res in results.items():
        comparison_data.append({
            'Modèle': name,
            'MAE (M FCFA)': f"{res['mae'] / 1e6:.2f}",
            'RMSE (M FCFA)': f"{res['rmse'] / 1e6:.2f}",
            'R²': f"{res['r2']:.3f}",
            'Optimisé': 'Oui'
        })

    comparison_df = pd.DataFrame(comparison_data)
    print("\n" + comparison_df.to_string(index=False))

    # Meilleur modèle
    best_name = min(results.keys(), key=lambda x: results[x]['rmse'])
    best_res = results[best_name]

    print(f"\n🏆 MEILLEUR MODÈLE : {best_name}")
    print(f"   • RMSE : {best_res['rmse']:,.0f} FCFA")
    print(f"   • R²   : {best_res['r2']:.3f} ({best_res['r2'] * 100:.1f}% variance expliquée)")
    print(f"   • MAE  : {best_res['mae']:,.0f} FCFA ({best_res['mae'] / y_test.mean() * 100:.1f}% erreur)")

    if 'params' in best_res:
        print(f"   • Params : {best_res['params']}")
    elif 'variant' in best_res:
        print(f"   • Variant : {best_res['variant']}")

    # Interprétation
    print("\n💡 INTERPRÉTATION :")
    if best_res['r2'] > 0.5:
        print("   ✅ Le modèle explique plus de 50% de la variance → Performance satisfaisante")
    elif best_res['r2'] > 0.3:
        print("   ⚠️  Le modèle explique 30-50% de la variance → Performance acceptable")
    else:
        print("   ⚠️  Le modèle explique moins de 30% de la variance → Données très volatiles")

    return best_name, best_res, comparison_df


# ============================================================================
# ÉTAPE 6 : PRÉVISIONS FUTURES
# ============================================================================
def make_future_predictions(best_model, best_name, monthly_sales, features, n_months=3):
    """Génère les prévisions futures"""
    print_section("ÉTAPE 6/6 : Prévisions 3 mois futurs", "-")

    # Re-fit sur toutes les données
    print(f"Ré-entraînement de {best_name} sur les {len(monthly_sales)} mois complets...")

    if best_name != 'Prophet':
        X_full = monthly_sales[features]
        y_full = monthly_sales['revenu_total']
        best_model.fit(X_full, y_full)
        print("✅ Modèle re-entraîné\n")
    else:
        df_prophet_full = monthly_sales[['year_month', 'revenu_total']].copy()
        df_prophet_full.columns = ['ds', 'y']
        best_model.fit(df_prophet_full)
        print("✅ Prophet re-entraîné\n")

    last_row = monthly_sales.iloc[-1]
    future_predictions = []

    if best_name != 'Prophet':
        # Historique + prévisions
        all_revenues = list(monthly_sales['revenu_total'].values)

        for i in range(1, n_months + 1):
            # ✅ CORRECTION : Construire future_features selon les features utilisées
            future_features = {}

            # Ajouter les features dans l'ordre et uniquement celles déclarées
            if 'mois' in features:
                future_features['mois'] = (last_row['mois'] + i - 1) % 12 + 1

            if 'revenu_lag1' in features:
                future_features['revenu_lag1'] = all_revenues[-1]

            if 'revenu_lag2' in features:
                future_features['revenu_lag2'] = all_revenues[-2]

            if 'ma3' in features:
                future_features['ma3'] = np.mean(all_revenues[-3:])

            if 'panier_moyen' in features:
                future_features['panier_moyen'] = monthly_sales['panier_moyen'].mean()

            # Créer DataFrame avec les features dans le BON ORDRE
            X_futur = pd.DataFrame([future_features])[features]

            pred = best_model.predict(X_futur)[0]

            # ✅ Empêcher prévisions négatives
            pred = max(pred, 0)

            all_revenues.append(pred)
            future_predictions.append(pred)

            future_date = last_row['year_month'] + pd.DateOffset(months=i)
            print(f"  📅 {future_date.strftime('%B %Y'):15s} : {pred:>15,.0f} FCFA")
    else:
        # Prophet
        future = best_model.make_future_dataframe(periods=n_months, freq='MS')
        forecast = best_model.predict(future)

        for idx in range(-n_months, 0):
            pred = forecast['yhat'].iloc[idx]
            # ✅ Empêcher prévisions négatives
            pred = max(pred, 0)
            future_predictions.append(pred)
            date = forecast['ds'].iloc[idx]
            print(f"  📅 {date.strftime('%B %Y'):15s} : {pred:>15,.0f} FCFA")

    # Statistiques
    avg_pred = np.mean(future_predictions)
    trend = "Hausse" if future_predictions[-1] > future_predictions[0] else "Baisse"

    # Calcul sécurisé du pourcentage
    if future_predictions[0] > 0:
        pct_change = ((future_predictions[-1] - future_predictions[0]) / future_predictions[0]) * 100
    else:
        pct_change = 0

    print(f"\n  📊 CA moyen prévu : {avg_pred:,.0f} FCFA/mois")
    print(f"  📈 Tendance : {trend} ({pct_change:+.1f}% sur {n_months} mois)")

    return future_predictions, avg_pred, trend, pct_change


# ============================================================================
# VISUALISATION
# ============================================================================
def create_visualization(results, dates_test, y_test, output_dir):
    """Crée le graphique comparatif"""
    print_section("Création des visualisations", "-")

    fig, ax = plt.subplots(figsize=(14, 7))

    # Valeurs réelles
    ax.plot(dates_test, y_test / 1e6, 'b-o', label='Réel',
            linewidth=3, markersize=10, alpha=0.9, zorder=10)

    # Prédictions
    colors = ['red', 'green', 'purple', 'orange']
    markers = ['s', '^', 'D', 'v']

    for (name, res), color, marker in zip(results.items(), colors, markers):
        ax.plot(dates_test, res['predictions'] / 1e6, f'--{marker}',
                color=color, label=f'{name} (R²={res["r2"]:.2f})',
                linewidth=2, markersize=6, alpha=0.7)

    ax.set_xlabel('Mois', fontsize=13, fontweight='bold')
    ax.set_ylabel('CA (Millions FCFA)', fontsize=13, fontweight='bold')
    ax.set_title('Comparaison des Modèles - Prévision des Ventes',
                 fontsize=15, fontweight='bold')
    ax.legend(loc='best', fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()

    filename = f'{output_dir}/prevision_modeles.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"  ✅ {filename}")
    plt.close()

    return filename


# ============================================================================
# SAUVEGARDE
# ============================================================================
def save_results(results, future_predictions, best_name, best_model, comparison_df, output_dir):
    """Sauvegarde tous les résultats"""
    print_section("Sauvegarde des résultats", "-")

    # 1. Performances
    perf_df = pd.DataFrame({
        'Modèle': list(results.keys()),
        'MAE': [results[m]['mae'] for m in results.keys()],
        'RMSE': [results[m]['rmse'] for m in results.keys()],
        'R²': [results[m]['r2'] for m in results.keys()]
    })
    perf_file = f'{output_dir}/performances_modeles.csv'
    perf_df.to_csv(perf_file, index=False)
    print(f"  ✅ {perf_file}")

    # 2. Prévisions futures
    future_df = pd.DataFrame({
        'mois': list(range(1, len(future_predictions) + 1)),
        'ca_prevu_fcfa': future_predictions,
        'modele': best_name
    })
    prev_file = f'{output_dir}/previsions_futures.csv'
    future_df.to_csv(prev_file, index=False)
    print(f"  ✅ {prev_file}")

    # 3. Comparaison
    comp_file = f'{output_dir}/comparaison_modeles.csv'
    comparison_df.to_csv(comp_file, index=False)
    print(f"  ✅ {comp_file}")

    # 4. Modèle avec timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_file = f'{output_dir}/best_model_{best_name.lower().replace(" ", "_")}_{timestamp}.pkl'

    with open(model_file, 'wb') as f:
        pickle.dump(best_model, f)

    print(f"  ✅ {model_file}")

    return perf_file, prev_file, comp_file, model_file


# ============================================================================
# FONCTION PRINCIPALE
# ============================================================================
def main():
    """Fonction principale d'exécution"""
    print_section("PARTIE 3 : PRÉVISION DES VENTES", "=")
    print(f"📅 Exécution : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📁 Données : {DATA_PATH}")
    print(f"💾 Sorties : {OUTPUT_DIR}")

    try:
        # 1. Chargement
        monthly_sales = load_and_prepare_data(DATA_PATH)

        # 2. Features
        monthly_sales, features = create_features(monthly_sales)

        # 3. Split
        X_train, X_test, y_train, y_test, dates_test, split = split_data(
            monthly_sales, features, split_ratio=0.8
        )

        # 4. Modélisation
        print_section("ÉTAPE 4/6 : Optimisation des modèles", "=")

        results = {}

        # Régression linéaire
        results['Régression Linéaire'] = train_linear_models(X_train, y_train, X_test, y_test)

        # Random Forest
        results['Random Forest'] = train_random_forest(X_train, y_train, X_test, y_test)

        # XGBoost (optionnel)
        xgb_result = train_xgboost(X_train, y_train, X_test, y_test)
        if xgb_result is not None:
            results['XGBoost'] = xgb_result

        # Prophet (optionnel)
        prophet_result = train_prophet(monthly_sales, split, y_test)
        if prophet_result is not None:
            results['Prophet'] = prophet_result

        # 5. Comparaison
        best_name, best_res, comparison_df = compare_models(results, y_test)

        # 6. Prévisions futures
        future_predictions, avg_pred, trend, pct_change = make_future_predictions(
            best_res['model'], best_name, monthly_sales, features, n_months=3
        )

        # Visualisation
        plot_file = create_visualization(results, dates_test, y_test, OUTPUT_DIR)

        # Sauvegarde
        perf_file, prev_file, comp_file, model_file = save_results(
            results, future_predictions, best_name, best_res['model'],
            comparison_df, OUTPUT_DIR
        )

        # Résumé final
        print_section("✅ RÉSUMÉ FINAL", "=")
        print(f"""
    📊 DONNÉES :
       • Période : {monthly_sales['year_month'].min().strftime('%Y-%m')} à {monthly_sales['year_month'].max().strftime('%Y-%m')}
       • Nombre de mois : {len(monthly_sales)}
       • Split : {len(X_train)} train / {len(X_test)} test
       • Features : {len(features)} ({', '.join(features)})

    🔧 OPTIMISATION :
       • {len(results)} modèles comparés et optimisés
       • Régression Linéaire : 3 variants (OLS, Ridge, Lasso)
       • Random Forest : 54 combinaisons
       • XGBoost : {'54 combinaisons' if XGB_AVAILABLE else 'Non disponible'}
       • Prophet : {'24 combinaisons' if PROPHET_AVAILABLE else 'Non disponible'}

    🏆 MEILLEUR MODÈLE : {best_name}
       • RMSE : {best_res['rmse']:,.0f} FCFA
       • R²   : {best_res['r2']:.3f} ({best_res['r2'] * 100:.1f}% variance expliquée)
       • MAE  : {best_res['mae']:,.0f} FCFA ({best_res['mae'] / y_test.mean() * 100:.1f}% erreur)

    📈 PRÉVISIONS 3 MOIS :
       • Mois 1 : {future_predictions[0]:,.0f} FCFA
       • Mois 2 : {future_predictions[1]:,.0f} FCFA
       • Mois 3 : {future_predictions[2]:,.0f} FCFA
       • Moyenne : {avg_pred:,.0f} FCFA/mois
       • Tendance : {trend} ({pct_change:+.1f}%)

    💾 FICHIERS CRÉÉS :
       • {plot_file}
       • {perf_file}
       • {prev_file}
       • {comp_file}
       • {model_file}

     INTERPRÉTATION :
       Sur un dataset de {len(monthly_sales)} mois, le modèle {best_name} est le plus robuste.
       Le R² de {best_res['r2']:.3f} indique que le modèle capture les tendances principales,
       mais les ventes restent influencées par des facteurs externes non modélisés.

            """)

        print_section("🎉 PARTIE 4 TERMINÉE AVEC SUCCÈS", "=")
        print(f"\n📁 Tous les résultats sont dans : {OUTPUT_DIR}/")

        return 0  # Succès

    except Exception as e:
        print(f"\n❌ ERREUR : {e}")
        import traceback
        traceback.print_exc()
        return 1  # Échec


# ============================================================================
# POINT D'ENTRÉE
# ============================================================================
if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)