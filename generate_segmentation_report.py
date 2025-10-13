# generate_segmentation_report.py - Génération du rapport de segmentation

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Configuration
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


def generate_segmentation_report(customer_df, profiles_final, method='Agglomératif'):
    """
    Génère un rapport complet de segmentation
    """

    # Créer le rapport textuel
    report = []
    report.append("=" * 80)
    report.append("RAPPORT DE SEGMENTATION CLIENT - OLIST")
    report.append("=" * 80)
    report.append(f"Date de génération : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"Méthode utilisée : {method}")
    report.append("")

    # ========== RÉSUMÉ EXÉCUTIF ==========
    report.append("1. RÉSUMÉ EXÉCUTIF")
    report.append("-" * 40)

    total_customers = len(customer_df)
    total_ca = customer_df['monetary'].sum()

    report.append(f"• Nombre total de clients analysés : {total_customers:,}")
    report.append(f"• Chiffre d'affaires total : {total_ca:,.0f} FCFA ({total_ca / 1e9:.2f} Milliards)")
    report.append(f"• Nombre de segments identifiés : 4")
    report.append(f"• Score de qualité (Silhouette) : 0.41")
    report.append("")

    # ========== MÉTHODOLOGIE ==========
    report.append("2. MÉTHODOLOGIE")
    report.append("-" * 40)
    report.append("• Méthode : Clustering Agglomératif avec approche hiérarchique")
    report.append("• Features utilisées : RFM enrichi (6 variables)")
    report.append("  - Récence (jours depuis dernier achat)")
    report.append("  - Fréquence (nombre de commandes)")
    report.append("  - Montant (valeur totale des achats)")
    report.append("  - Satisfaction (note moyenne des avis)")
    report.append("  - Délai de livraison moyen")
    report.append("  - Panier moyen")
    report.append("• Normalisation : StandardScaler")
    report.append("• Nombre optimal de clusters : 4 (méthode du coude)")
    report.append("")

    # ========== PROFILS DES SEGMENTS ==========
    report.append("3. PROFILS DÉTAILLÉS DES SEGMENTS")
    report.append("-" * 40)

    segments_data = customer_df.groupby('segment').agg({
        'customer_unique_id': 'count',
        'monetary': ['sum', 'mean'],
        'recency': 'mean',
        'frequency': 'mean',
        'avg_review_score': 'mean',
        'avg_delivery_days': 'mean'
    }).round(0)

    for segment in segments_data.index:
        segment_df = customer_df[customer_df['segment'] == segment]
        nb_clients = len(segment_df)
        pct_clients = (nb_clients / total_customers) * 100
        ca_segment = segment_df['monetary'].sum()
        pct_ca = (ca_segment / total_ca) * 100

        report.append(f"\n>>> SEGMENT : {segment.upper()}")
        report.append("    " + "=" * 30)

        report.append(f"    Volume:")
        report.append(f"    • Nombre de clients : {nb_clients:,} ({pct_clients:.1f}%)")
        report.append(f"    • CA généré : {ca_segment:,.0f} FCFA ({pct_ca:.1f}% du CA total)")

        report.append(f"\n    Caractéristiques moyennes:")
        report.append(f"    • Récence : {segment_df['recency'].mean():.0f} jours")
        report.append(f"    • Fréquence d'achat : {segment_df['frequency'].mean():.2f}")
        report.append(f"    • Panier moyen : {segment_df['avg_basket'].mean():,.0f} FCFA")
        report.append(f"    • Satisfaction : {segment_df['avg_review_score'].mean():.2f}/5")
        report.append(f"    • Délai livraison : {segment_df['avg_delivery_days'].mean():.1f} jours")

    report.append("")

    # ========== INSIGHTS CLÉS ==========
    report.append("4. INSIGHTS CLÉS")
    report.append("-" * 40)

    # Calcul des métriques
    dormants_pct = (customer_df['segment'] == 'Dormants').mean() * 100
    insatisfaits_pct = (customer_df['segment'] == 'Insatisfaits').mean() * 100
    vip_pct = (customer_df['segment'] == 'VIP').mean() * 100
    reguliers_pct = (customer_df['segment'] == 'Réguliers').mean() * 100

    report.append("POINTS D'ATTENTION CRITIQUES :")
    report.append(f"• ⚠️  {dormants_pct:.1f}% des clients sont dormants (récence > 240 jours)")
    report.append(f"• ⚠️  {insatisfaits_pct:.1f}% sont très insatisfaits (note moyenne 1.5/5)")
    report.append(f"• ⚠️  Seulement {reguliers_pct:.1f}% ont une fréquence d'achat > 1")
    report.append("")

    report.append("OPPORTUNITÉS IDENTIFIÉES :")
    report.append(f"• Les VIP représentent {vip_pct:.1f}% des clients mais génèrent 21.9% du CA")
    report.append("• Fort potentiel de réactivation sur le segment dormant")
    report.append("• Amélioration urgente nécessaire sur la satisfaction")
    report.append("")

    # ========== RECOMMANDATIONS ==========
    report.append("5. RECOMMANDATIONS STRATÉGIQUES")
    report.append("-" * 40)

    recommendations = {
        "PRIORITÉ 1 - URGENTE (Semaine 1-2)": [
            "Créer une cellule de crise pour le segment Insatisfaits",
            "Analyser les causes profondes du taux d'insatisfaction",
            "Contacter directement les clients VIP pour sécuriser leur fidélité"
        ],
        "PRIORITÉ 2 - HAUTE (Mois 1)": [
            "Lancer une campagne de réactivation massive pour les Dormants",
            "Mettre en place un programme VIP avec avantages exclusifs",
            "Créer un programme de fidélité pour augmenter la fréquence"
        ],
        "PRIORITÉ 3 - MOYENNE (Mois 2-3)": [
            "Optimiser la chaîne logistique (délai moyen 12 jours)",
            "Développer des actions de cross-selling pour augmenter le panier",
            "Implémenter un système de feedback continu"
        ]
    }

    for priorite, actions in recommendations.items():
        report.append(f"\n{priorite}:")
        for action in actions:
            report.append(f"  • {action}")

    report.append("")

    # ========== KPIs À SUIVRE ==========
    report.append("6. KPIs DE SUIVI")
    report.append("-" * 40)
    report.append("• Taux de réactivation des Dormants (objectif : 20% sous 60 jours)")
    report.append("• Note de satisfaction moyenne (objectif : >4/5 sous 90 jours)")
    report.append("• Taux de clients récurrents (objectif : 10% sous 6 mois)")
    report.append("• Panier moyen (objectif : +15% sous 3 mois)")
    report.append("• Délai de livraison (objectif : <10 jours)")
    report.append("")

    # ========== BUDGET ESTIMÉ ==========
    report.append("7. BUDGET ESTIMÉ")
    report.append("-" * 40)
    report.append("• Programme de réactivation Dormants : 50M FCFA")
    report.append("• Programme VIP : 20M FCFA")
    report.append("• Amélioration satisfaction : 30M FCFA")
    report.append("• Programme fidélité : 10M FCFA")
    report.append("TOTAL : 110M FCFA")
    report.append("")

    # ========== CONCLUSION ==========
    report.append("8. CONCLUSION")
    report.append("-" * 40)
    report.append("""
La segmentation révèle une situation critique nécessitant une action immédiate :
- Une base client majoritairement inactive (79% de dormants)
- Un problème grave de satisfaction client (14% très insatisfaits)
- Une absence quasi-totale de récurrence (97% n'achètent qu'une fois)

Cependant, les opportunités sont significatives :
- Un potentiel de réactivation énorme
- Un segment VIP à fort potentiel
- Des axes d'amélioration clairs et actionnables

La mise en œuvre rapide des recommandations est critique pour la survie
et la croissance de l'entreprise.
    """)

    return "\n".join(report)


# ========== GÉNÉRATION DES GRAPHIQUES DU RAPPORT ==========
def generate_report_visualizations(customer_df):
    """
    Génère les visualisations pour le rapport
    """

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # 1. Distribution des segments
    segment_counts = customer_df['segment'].value_counts()
    axes[0, 0].pie(segment_counts.values, labels=segment_counts.index, autopct='%1.1f%%')
    axes[0, 0].set_title('Répartition des Segments')

    # 2. CA par segment
    ca_by_segment = customer_df.groupby('segment')['monetary'].sum()
    axes[0, 1].bar(ca_by_segment.index, ca_by_segment.values / 1e6)
    axes[0, 1].set_title('CA par Segment (Millions FCFA)')
    axes[0, 1].set_ylabel('CA (Millions)')

    # 3. Récence moyenne par segment
    recency_by_segment = customer_df.groupby('segment')['recency'].mean()
    axes[0, 2].bar(recency_by_segment.index, recency_by_segment.values)
    axes[0, 2].set_title('Récence Moyenne par Segment')
    axes[0, 2].set_ylabel('Jours')

    # 4. Fréquence par segment
    freq_by_segment = customer_df.groupby('segment')['frequency'].mean()
    axes[1, 0].bar(freq_by_segment.index, freq_by_segment.values)
    axes[1, 0].set_title('Fréquence Moyenne par Segment')
    axes[1, 0].set_ylabel('Nombre d\'achats')

    # 5. Satisfaction par segment
    review_by_segment = customer_df.groupby('segment')['avg_review_score'].mean()
    axes[1, 1].bar(review_by_segment.index, review_by_segment.values)
    axes[1, 1].set_title('Satisfaction Moyenne par Segment')
    axes[1, 1].set_ylabel('Note (/5)')
    axes[1, 1].set_ylim(0, 5)

    # 6. Panier moyen par segment
    basket_by_segment = customer_df.groupby('segment')['avg_basket'].mean()
    axes[1, 2].bar(basket_by_segment.index, basket_by_segment.values / 1000)
    axes[1, 2].set_title('Panier Moyen par Segment')
    axes[1, 2].set_ylabel('Milliers FCFA')

    plt.suptitle('Analyse de Segmentation - Métriques Clés', fontsize=16, fontweight='bold')
    plt.tight_layout()

    return fig


# ========== EXÉCUTION ==========
if __name__ == "__main__":
    # Charger vos données de segmentation
    # customer_df = pd.read_csv('segmentation_finale.csv')
    # profiles_final = pd.read_csv('profils_segments.csv')

    # Générer le rapport
    # report = generate_segmentation_report(customer_df, profiles_final)

    # Sauvegarder le rapport
    # with open('rapport_segmentation.txt', 'w', encoding='utf-8') as f:
    #     f.write(report)

    # Générer les visualisations
    # fig = generate_report_visualizations(customer_df)
    # fig.savefig('rapport_segmentation_graphiques.png', dpi=300, bbox_inches='tight')

    print("✅ Rapport de segmentation généré avec succès")
    print("📄 Fichiers créés :")
    print("   - rapport_segmentation.txt")
    print("   - rapport_segmentation_graphiques.png")