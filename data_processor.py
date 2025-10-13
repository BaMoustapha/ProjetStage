"""
Module de création de la table d'analyse finale
"""
import pandas as pd
from config import TAUX_BRL_FCFA, ESSENTIAL_COLUMNS


def join_tables(dfs):
    """
    Effectue les jointures entre tables - Version améliorée
    """
    print("\n🔗 JOINTURES DES TABLES")
    print("-" * 40)

    # Jointure products + translation
    products = dfs['products'].merge(
        dfs['translation'],
        on='product_category_name',
        how='left'
    )

    # Jointure principale avec les nouvelles colonnes
    df = (
        dfs['order_items']
        .merge(dfs['orders'], on='order_id', how='left')
        .merge(products[['product_id', 'product_category_name_english']],
               on='product_id', how='left')
        .merge(dfs['customers'][['customer_id', 'customer_unique_id', 'customer_city', 'customer_state']],
               # ← Ajouter customer_unique_id
               on='customer_id', how='left')
        .merge(dfs['order_reviews'][['order_id', 'review_score']],  # ← Ajouter la jointure avec review_score
               on='order_id', how='left')
    )

    print(f"  ✅ Table jointe : {len(df):,} lignes")

    return df


def calculate_metrics(df):
    """
    Calcule les métriques dérivées - Version améliorée
    """
    print("\n📊 CALCUL DES MÉTRIQUES")
    print("-" * 40)

    # Conversions monétaires (existantes)
    df['price_fcfa'] = df['price'] * TAUX_BRL_FCFA
    df['freight_value_fcfa'] = df['freight_value'] * TAUX_BRL_FCFA
    df['total_amount_fcfa'] = df['price_fcfa'] + df['freight_value_fcfa']

    # Métriques livraison (existantes)
    df['delivery_days'] = (
            pd.to_datetime(df['order_delivered_customer_date']) -
            pd.to_datetime(df['order_purchase_timestamp'])
    ).dt.days

    df['delivery_vs_estimate'] = (
            pd.to_datetime(df['order_delivered_customer_date']) -
            pd.to_datetime(df['order_estimated_delivery_date'])
    ).dt.days

    # Nouvelles métriques basées sur review_score
    df['is_high_rating'] = df['review_score'] >= 4  # ← Nouveau
    df['is_low_rating'] = df['review_score'] <= 2  # ← Nouveau

    print("  ✅ Métriques calculées (incluant les nouvelles métriques review)")

    return df

def select_final_columns(df):
    """
    Sélectionne les colonnes finales
    """
    final_cols = [col for col in ESSENTIAL_COLUMNS if col in df.columns]
    return df[final_cols]

def create_analysis_table(dfs):
    """
    Pipeline complet de création de la table d'analyse
    """
    print("\n📊 CRÉATION TABLE D'ANALYSE")
    print("="*60)

    # 1. Jointures
    df = join_tables(dfs)

    # 2. Métriques
    df = calculate_metrics(df)

    # 3. Sélection colonnes
    df = select_final_columns(df)

    print(f"\n✅ Table finale : {len(df):,} lignes × {len(df.columns)} colonnes")

    return df