"""
Fonctions utilitaires pour le projet
"""
import pandas as pd
from config import OUTPUT_PATH


def save_dataframe(df, filename, subfolder=None):
    """
    Sauvegarde un DataFrame en CSV
    """
    if subfolder:
        path = OUTPUT_PATH / subfolder
        path.mkdir(exist_ok=True)
    else:
        path = OUTPUT_PATH

    filepath = path / filename
    df.to_csv(filepath, index=False, encoding='utf-8')

    file_size_mb = filepath.stat().st_size / (1024 * 1024)
    print(f"  ✅ {filename} sauvegardé ({file_size_mb:.2f} MB)")

    return filepath


def create_data_dictionary(df):
    """
    Crée un dictionnaire de données
    """
    return pd.DataFrame({
        'column': df.columns,
        'type': df.dtypes.astype(str),
        'non_null': df.notna().sum(),
        'null': df.isna().sum(),
        'null_%': (df.isna().sum() / len(df) * 100).round(2),
        'unique': df.nunique()
    })


def display_statistics(df):
    """
    Affiche les statistiques finales
    """
    print("\n📊 STATISTIQUES FINALES")
    print("=" * 60)

    # Volumétrie
    print("\n📈 VOLUMÉTRIE:")
    print(f"  • Lignes : {len(df):,}")
    print(f"  • Commandes : {df['order_id'].nunique():,}")
    print(f"  • Clients : {df['customer_id'].nunique():,}")
    print(f"  • Produits : {df['product_id'].nunique():,}")

    # Période
    date_min = pd.to_datetime(df['order_purchase_timestamp']).min()
    date_max = pd.to_datetime(df['order_purchase_timestamp']).max()
    print(f"\n📅 PÉRIODE:")
    print(f"  • Du {date_min:%Y-%m-%d} au {date_max:%Y-%m-%d}")
    print(f"  • Durée : {(date_max - date_min).days} jours")

    # Financier
    ca_total = df['price_fcfa'].sum()
    panier_moyen = df.groupby('order_id')['price_fcfa'].sum().mean()
    print(f"\n💰 FINANCIER:")
    print(f"  • CA total : {ca_total:,.0f} FCFA")
    print(f"  • Panier moyen : {panier_moyen:,.0f} FCFA")

    # Top catégories
    print(f"\n🏆 TOP 5 CATÉGORIES:")
    top_cats = df['product_category_name_english'].value_counts().head(5)
    for i, (cat, count) in enumerate(top_cats.items(), 1):
        pct = count / len(df) * 100
        print(f"  {i}. {cat}: {pct:.1f}%")


def save_all_results(df_analysis, dfs, cleaning_report):
    """
    Sauvegarde tous les résultats
    """
    print("\n💾 SAUVEGARDE DES RÉSULTATS")
    print("=" * 60)

    # Table principale
    save_dataframe(df_analysis, 'olist_prepared_data.csv')

    # Tables nettoyées
    for table_name in ['orders', 'order_items', 'products', 'customers']:
        if table_name in dfs:
            save_dataframe(dfs[table_name], f'cleaned_{table_name}.csv')

    # Dictionnaire de données
    data_dict = create_data_dictionary(df_analysis)
    save_dataframe(data_dict, 'data_dictionary.csv')

    # Rapport de nettoyage
    save_dataframe(cleaning_report, 'cleaning_report.csv')