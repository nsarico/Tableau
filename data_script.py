import json
import os
import random
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

OUT_DIR = "data/raw"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. CUSTOMERS (2,000 rows)
cities = [
    ("Germany", "Baden-Württemberg", "Stuttgart", 48.7758, 9.1829),
    ("Germany", "Baden-Württemberg", "Göppingen", 48.7035, 9.6528),
    ("Germany", "Baden-Württemberg", "Tübingen", 48.5216, 9.0576),
    ("Germany", "Bavaria", "Munich", 48.1351, 11.5820),
    ("Germany", "Berlin", "Berlin", 52.5200, 13.4050),
    ("Germany", "Hesse", "Frankfurt", 50.1109, 8.6821),
    ("France", "Île-de-France", "Paris", 48.8566, 2.3522),
    ("Netherlands", "North Holland", "Amsterdam", 52.3676, 4.9041),
]
segments = ["Consumer", "Corporate", "Home Office"]
tiers = ["Bronze", "Silver", "Gold"]
start_date = datetime(2024, 1, 1)

customers = []
for cid in range(1, 2001):
    country, state, city, lat, lon = random.choice(cities)
    signup = start_date + timedelta(days=random.randint(0, 700))
    customers.append({
        "customer_id": f"CUST-{cid:04d}",
        "customer_name": f"Customer_{cid}",
        "segment": random.choices(segments, weights=[0.55, 0.30, 0.15])[0],
        "loyalty_tier": random.choices(tiers, weights=[0.6, 0.3, 0.1])[0],
        "country": country,
        "state": state,
        "city": city,
        "latitude": lat,
        "longitude": lon,
        "signup_date": signup.strftime("%Y-%m-%d"),
    })
df_customers = pd.DataFrame(customers)
df_customers.to_csv(f"{OUT_DIR}/customers.csv", index=False)

# 2. PRODUCTS (120 rows - skewed popularity for Pareto 80/20)
categories = {
    "Electronics": ["Audio", "Accessories", "Monitors", "Storage"],
    "Office Supplies": ["Paper", "Binders", "Art", "Storage"],
    "Furniture": ["Chairs", "Desks", "Bookcases", "Lighting"],
}
products = []
for pid in range(1, 121):
    cat = random.choice(list(categories.keys()))
    subcat = random.choice(categories[cat])
    base_cost = round(random.uniform(8, 350), 2)
    margin_mult = random.uniform(1.15, 1.85)
    products.append({
        "product_id": f"PROD-{pid:03d}",
        "product_name": f"{subcat}_Item_{pid}",
        "category": cat,
        "sub_category": subcat,
        "unit_cost": base_cost,
        "unit_price": round(base_cost * margin_mult, 2),
    })
df_products = pd.DataFrame(products)
df_products.to_csv(f"{OUT_DIR}/products.csv", index=False)

# 3. ORDERS BATCH 1 & BATCH 2 (with duplicates, bad rows, and schema evolution)
prod_weights = np.array([1 / (i ** 0.85) for i in range(1, 121)])
prod_weights /= prod_weights.sum()

def make_orders(n_rows, start_id, min_days, max_days, evolved_schema=False):
    rows = []
    for i in range(n_rows):
        cust = df_customers.iloc[random.randint(0, len(df_customers) - 1)]
        prod_idx = np.random.choice(len(df_products), p=prod_weights)
        prod = df_products.iloc[prod_idx]
        signup_dt = datetime.strptime(cust["signup_date"], "%Y-%m-%d")
        order_dt = signup_dt + timedelta(days=random.randint(min_days, max_days))
        if order_dt > datetime(2026, 11, 30):
            order_dt = datetime(2026, 11, 30) - timedelta(days=random.randint(0, 60))
        qty = random.choices([1, 2, 3, 4, 5, 8], weights=[0.45, 0.25, 0.15, 0.08, 0.05, 0.02])[0]
        discount = random.choices([0.0, 0.05, 0.10, 0.20], weights=[0.5, 0.25, 0.15, 0.10])[0]
        row = {
            "order_id": f"ORD-{start_id + i:06d}",
            "customer_id": cust["customer_id"],
            "product_id": prod["product_id"],
            "order_timestamp": (order_dt + timedelta(hours=random.randint(0, 23), minutes=random.randint(0, 59))).isoformat(),
            "quantity": qty,
            "discount": discount,
            "status": random.choices(["COMPLETED", "RETURNED", "CANCELLED"], weights=[0.88, 0.07, 0.05])[0],
        }
        if evolved_schema:
            row["discount_code"] = random.choice(["NONE", "WELCOME10", "VIP20", "SUMMER"])
            row["channel"] = random.choice(["Web", "Mobile App", "Partner"])
        rows.append(row)

    df = pd.DataFrame(rows)
    # Inject 1% exact duplicates + 1% quarantine edge cases (null customer_id or negative quantity)
    dups = df.sample(frac=0.01, random_state=SEED)
    df = pd.concat([df, dups], ignore_index=True)
    bad_idx = df.sample(frac=0.01, random_state=SEED + 1).index
    for idx in bad_idx[: len(bad_idx) // 2]:
        df.loc[idx, "customer_id"] = None
    for idx in bad_idx[len(bad_idx) // 2 :]:
        df.loc[idx, "quantity"] = -3
    return df

df_b1 = make_orders(10000, 1, 0, 400, evolved_schema=False)
df_b2 = make_orders(5000, 10001, 200, 700, evolved_schema=True)
df_b1.to_csv(f"{OUT_DIR}/orders_batch1.csv", index=False)
df_b2.to_csv(f"{OUT_DIR}/orders_batch2.csv", index=False)

# 4. CUSTOMER UPDATES (300 rows for SCD Type 1 / Type 2 MERGE)
upd_sample = df_customers.sample(300, random_state=SEED).copy()
upd_sample["loyalty_tier"] = upd_sample["loyalty_tier"].map({"Bronze": "Silver", "Silver": "Gold", "Gold": "Gold"})
upd_sample["city"] = upd_sample["city"].apply(lambda c: "Berlin" if c != "Berlin" else "Munich")
upd_sample["updated_at"] = "2026-10-15T10:00:00"
upd_sample[["customer_id", "loyalty_tier", "city", "updated_at"]].to_csv(f"{OUT_DIR}/customer_updates.csv", index=False)

# 5. CLICKSTREAM EVENTS JSONL (with funnel steps & late-arriving data)
funnel = ["view", "cart", "checkout", "purchase"]
base_stream_time = datetime(2026, 11, 1, 8, 0, 0)
with open(f"{OUT_DIR}/clickstream_events.jsonl", "w") as f:
    for eid in range(1, 25001):
        cid = f"CUST-{random.randint(1, 2000):04d}"
        pid = f"PROD-{random.randint(1, 120):03d}"
        event_dt = base_stream_time + timedelta(seconds=random.randint(0, 86400 * 7))
        # 5% of events arrive 15–90 minutes late
        lag = random.randint(900, 5400) if random.random() < 0.05 else random.randint(1, 30)
        arrival_dt = event_dt + timedelta(seconds=lag)
        step = random.choices(funnel, weights=[0.50, 0.25, 0.15, 0.10])[0]
        record = {
            "event_id": f"EVT-{eid:06d}",
            "customer_id": cid,
            "product_id": pid,
            "funnel_step": step,
            "device": random.choice(["mobile", "desktop", "tablet"]),
            "event_time": event_dt.isoformat(),
            "arrival_time": arrival_dt.isoformat(),
        }
        f.write(json.dumps(record) + "\n")

print("Generated all 5 datasets in data/raw/ successfully.")
