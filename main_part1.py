"""
Script principal - Partie 1 : Collecte et Préparation des Données
"""
import sys
from datetime import datetime

# Import des modules
from config import *
from data_loader import load_data
from data_cleaner import clean_data
from feature_engineering import enrich_features
from data_processor import create_analysis_table
from utils import save_all_results, display_statistics


def main():
    """
    Fonction principale d'exécution de la Partie 1
    """
    print("=" * 80)
    print("📊 PARTIE 1 : COLLECTE ET PRÉPARATION DES DONNÉES")
    print("=" * 80)
    print(f"📅 Exécution : {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"📁 Répertoire de travail : {BASE_DIR}")
    print(f"💱 Taux de conversion : 1 BRL = {TAUX_BRL_FCFA} FCFA")
    print("=" * 80)

    try:
        # 1. Chargement
        print("\n" + "=" * 60)
        print("ÉTAPE 1/5 : CHARGEMENT")
        print("=" * 60)
        dfs, cleaning_report = load_data()

        # 2. Nettoyage
        print("\n" + "=" * 60)
        print("ÉTAPE 2/5 : NETTOYAGE")
        print("=" * 60)
        dfs, corrections = clean_data(dfs)

        # 3. Enrichissement
        print("\n" + "=" * 60)
        print("ÉTAPE 3/5 : ENRICHISSEMENT")
        print("=" * 60)
        dfs = enrich_features(dfs)

        # 4. Création table finale
        print("\n" + "=" * 60)
        print("ÉTAPE 4/5 : CRÉATION TABLE D'ANALYSE")
        print("=" * 60)
        df_analysis = create_analysis_table(dfs)

        # 5. Sauvegarde et statistiques
        print("\n" + "=" * 60)
        print("ÉTAPE 5/5 : SAUVEGARDE ET STATISTIQUES")
        print("=" * 60)
        save_all_results(df_analysis, dfs, cleaning_report)
        display_statistics(df_analysis)

        # Succès
        print("\n" + "=" * 80)
        print("✅ PARTIE 1 TERMINÉE AVEC SUCCÈS")
        print("=" * 80)
        print(f"\n📁 Fichiers créés dans : {OUTPUT_PATH}")
        print("\n🚀 Prochaine étape : python main_part2.py")

        return df_analysis

    except Exception as e:
        print(f"\n❌ ERREUR : {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    df_analysis = main()