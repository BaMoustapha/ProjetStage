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
    Affiche les statistiques finales - Version améliorée
    """
    print("\n📊 STATISTIQUES FINALES")
    print("=" * 60)

    # Volumétrie (existante)
    print("\n📈 VOLUMÉTRIE:")
    print(f"  • Lignes : {len(df):,}")
    print(f"  • Commandes : {df['order_id'].nunique():,}")
    print(f"  • Clients uniques : {df['customer_unique_id'].nunique():,}")  # ← Modifié
    print(f"  • Produits : {df['product_id'].nunique():,}")

    # Période (existante)
    date_min = pd.to_datetime(df['order_purchase_timestamp']).min()
    date_max = pd.to_datetime(df['order_purchase_timestamp']).max()
    print(f"\n📅 PÉRIODE:")
    print(f"  • Du {date_min:%Y-%m-%d} au {date_max:%Y-%m-%d}")
    print(f"  • Durée : {(date_max - date_min).days} jours")

    # Financier (existante)
    ca_total = df['price_fcfa'].sum()
    panier_moyen = df.groupby('order_id')['price_fcfa'].sum().mean()
    print(f"\n💰 FINANCIER:")
    print(f"  • CA total : {ca_total:,.0f} FCFA")
    print(f"  • Panier moyen : {panier_moyen:,.0f} FCFA")

    # Nouveau: Statistiques sur les reviews
    if 'review_score' in df.columns:
        review_stats = df['review_score'].describe()
        satisfaction_rate = (df['review_score'] >= 4).mean() * 100

        print(f"\n⭐ SATISFACTION CLIENT:")
        print(f"  • Note moyenne : {review_stats['mean']:.2f}/5")
        print(f"  • Taux de satisfaction (≥4/5) : {satisfaction_rate:.1f}%")
        print(f"  • Avis recueillis : {df['review_score'].notna().sum():,}")

    # Top catégories (existante)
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