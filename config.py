"""
Configuration globale pour le projet Olist
"""
from pathlib import Path

# ========== CHEMINS ==========
BASE_DIR = Path.cwd()
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_PATH = OUTPUT_DIR / "prepared"

# Créer les dossiers s'ils n'existent pas
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
OUTPUT_PATH.mkdir(exist_ok=True)

# Fichiers
DB_PATH = DATA_DIR / "olist.db"

# ========== CONSTANTES ==========
TAUX_BRL_FCFA = 110

# ========== CONFIGURATION PANDAS ==========
import pandas as pd
import warnings

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)
pd.set_option('display.float_format', '{:.2f}'.format)

# ========== TABLES À CHARGER ==========
TABLES_TO_LOAD = [
    'orders', 'order_items', 'order_pymts', 'order_reviews',
    'products', 'sellers', 'customers', 'geoloc', 'translation'
]

# ========== COLONNES CRITIQUES PAR TABLE ==========
CRITICAL_COLUMNS = {
    'order_items': ['order_id', 'product_id', 'price'],
    'orders': ['order_id', 'customer_id'],
    'products': ['product_id'],
    'customers': ['customer_id', 'customer_unique_id'],
    'sellers': ['seller_id'],
    'order_reviews': ['review_id', 'order_id', 'review_score']
}

# ========== COLONNES FINALES ==========
ESSENTIAL_COLUMNS = [
    'order_id', 'order_item_id', 'product_id', 'customer_id', 'customer_unique_id',
    'order_purchase_timestamp', 'order_delivered_customer_date',
    'order_year', 'order_month', 'order_day', 'order_hour', 'order_quarter',
    'order_weekday', 'order_month_name', 'is_weekend', 'order_period',
    'order_status', 'price', 'freight_value',
    'price_fcfa', 'freight_value_fcfa', 'total_amount_fcfa',
    'product_category_name_english',
    'customer_city', 'customer_state',
    'delivery_days', 'delivery_vs_estimate', 'review_score'
]