"""
Module d'enrichissement des features
"""
import pandas as pd


def get_day_period(hour):
    """Détermine la période de la journée"""
    if 6 <= hour < 12:
        return 'Morning'
    elif 12 <= hour < 14:
        return 'Noon'
    elif 14 <= hour < 18:
        return 'Afternoon'
    elif 18 <= hour < 22:
        return 'Evening'
    else:
        return 'Night'


def add_temporal_features(dfs):
    """
    Ajoute les features temporelles enrichies
    """
    print("\n🎯 ENRICHISSEMENT TEMPOREL")
    print("-" * 40)

    if 'orders' not in dfs:
        return dfs

    timestamp = pd.to_datetime(dfs['orders']['order_purchase_timestamp'])

    # Features numériques
    dfs['orders']['order_year'] = timestamp.dt.year
    dfs['orders']['order_month'] = timestamp.dt.month
    dfs['orders']['order_day'] = timestamp.dt.day
    dfs['orders']['order_hour'] = timestamp.dt.hour
    dfs['orders']['order_quarter'] = timestamp.dt.quarter

    # Features textuelles
    dfs['orders']['order_weekday'] = timestamp.dt.day_name()
    dfs['orders']['order_month_name'] = timestamp.dt.month_name()

    # Indicateurs
    dfs['orders']['is_weekend'] = timestamp.dt.dayofweek.isin([5, 6])

    # Période journée
    dfs['orders']['order_period'] = dfs['orders']['order_hour'].apply(get_day_period)

    print("  ✅ Features temporelles ajoutées")

    return dfs


def enrich_features(dfs):
    """
    Pipeline complet d'enrichissement
    """
    print("\n✨ ENRICHISSEMENT DES FEATURES")
    print("=" * 60)

    # Ajouter features temporelles
    dfs = add_temporal_features(dfs)

    # Ici on pourrait ajouter d'autres enrichissements

    return dfs