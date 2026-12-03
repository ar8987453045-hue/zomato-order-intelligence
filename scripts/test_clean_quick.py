import sys
sys.path.insert(0, ".")
import pandas as pd
from src.cleaning import clean_orders

raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
clean, log = clean_orders(raw)
print(log)
print(clean.dtypes)