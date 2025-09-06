"""
Module de nettoyage et validation des données
"""
import pandas as pd
import numpy as np


def validate_referential_integrity(dfs):
    """
    Valide l'intégrité référentielle entre les tables
    """
    print("\n🔧 VALIDATION INTÉGRITÉ RÉFÉRENTIELLE")
    print("-" * 40)

    corrections = []

    # Order_items doit référencer des commandes existantes
    valid_orders = set(dfs['orders']['order_id'])
    before = len(dfs['order_items'])
    dfs['order_items'] = dfs['order_items'][
        dfs['order_items']['order_id'].isin(valid_orders)
    ]
    after = len(dfs['order_items'])

    if before > after:
        corrections.append(f"{before - after} order_items orphelins supprimés")
        print(f"  ✅ {corrections[-1]}")

    return dfs, corrections


def fix_aberrant_values(dfs):
    """
    Corrige les valeurs aberrantes (prix négatifs, dates incohérentes)
    """
    print("\n🔧 CORRECTION DES VALEURS ABERRANTES")
    print("-" * 40)

    corrections = []

    # Prix négatifs
    if 'order_items' in dfs:
        # Prix
        mask_price = dfs['order_items']['price'] < 0
        if mask_price.any():
            dfs['order_items']['price'] = dfs['order_items']['price'].abs()
            corrections.append(f"{mask_price.sum()} prix négatifs corrigés")
            print(f"  ✅ {corrections[-1]}")

        # Frais de port
        mask_freight = dfs['order_items']['freight_value'] < 0
        if mask_freight.any():
            dfs['order_items']['freight_value'] = dfs['order_items']['freight_value'].abs()
            corrections.append(f"{mask_freight.sum()} frais négatifs corrigés")
            print(f"  ✅ {corrections[-1]}")

    # Dates incohérentes
    if 'orders' in dfs:
        # Convertir en datetime
        date_cols = ['order_purchase_timestamp', 'order_delivered_customer_date']
        for col in date_cols:
            if col in dfs['orders'].columns:
                dfs['orders'][col] = pd.to_datetime(dfs['orders'][col], errors='coerce')

        # Livraison avant achat
        mask = (dfs['orders']['order_delivered_customer_date'] <
                dfs['orders']['order_purchase_timestamp'])
        if mask.any():
            dfs['orders'].loc[mask, 'order_delivered_customer_date'] = pd.NaT
            corrections.append(f"{mask.sum()} dates incohérentes corrigées")
            print(f"  ✅ {corrections[-1]}")

    if not corrections:
        print("  ✅ Aucune correction nécessaire")

    return dfs, corrections


def clean_data(dfs):
    """
    Pipeline complet de nettoyage
    """
    print("\n🧹 NETTOYAGE DES DONNÉES")
    print("=" * 60)

    all_corrections = []

    # 1. Intégrité référentielle
    dfs, ref_corrections = validate_referential_integrity(dfs)
    all_corrections.extend(ref_corrections)

    # 2. Valeurs aberrantes
    dfs, val_corrections = fix_aberrant_values(dfs)
    all_corrections.extend(val_corrections)

    print(f"\n✅ Total : {len(all_corrections)} corrections appliquées")

    return dfs, all_corrections