"""Creates a synthetic e-commerce SQLite database (data/shop.db).

Tables: customers, products, orders, order_items.
Fixed seed, so results are reproducible. Swap in your own database
by pointing DB_PATH (in sql_agent.py) to any SQLite file.
"""
import os
import random
import sqlite3
from datetime import date, timedelta

random.seed(42)
os.makedirs("data", exist_ok=True)
path = "data/shop.db"
if os.path.exists(path):
    os.remove(path)
con = sqlite3.connect(path)
cur = con.cursor()

cur.executescript("""
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT NOT NULL,
    signup_date TEXT NOT NULL
);
CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    price REAL NOT NULL
);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    order_date TEXT NOT NULL,
    status TEXT NOT NULL            -- delivered / cancelled / returned
);
CREATE TABLE order_items (
    item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    quantity INTEGER NOT NULL
);
""")

cities = ["Lahore", "Karachi", "Islamabad", "Faisalabad", "Multan", "Peshawar", "Bahawalpur"]
first = ["Ali", "Ahmed", "Sara", "Fatima", "Usman", "Hina", "Bilal", "Ayesha", "Hamza", "Zainab",
         "Omar", "Maryam", "Hassan", "Noor", "Imran", "Sana", "Talha", "Iqra", "Danish", "Laiba"]
last = ["Khan", "Malik", "Sheikh", "Butt", "Raza", "Qureshi", "Ansari", "Chaudhry", "Siddiqui", "Mirza"]

start = date(2024, 1, 1)
customers = []
for i in range(1, 301):
    d = start + timedelta(days=random.randint(0, 540))
    customers.append((i, f"{random.choice(first)} {random.choice(last)}", random.choice(cities), d.isoformat()))
cur.executemany("INSERT INTO customers VALUES (?,?,?,?)", customers)

catalog = {
    "Electronics": [("Wireless Earbuds", 45), ("Power Bank", 25), ("Smart Watch", 80), ("Bluetooth Speaker", 40), ("USB Cable", 6)],
    "Clothing": [("T-Shirt", 12), ("Jeans", 30), ("Hoodie", 35), ("Sneakers", 55), ("Cap", 8)],
    "Home": [("Table Lamp", 18), ("Bedsheet Set", 28), ("Water Bottle", 9), ("Cushion Cover", 7), ("Wall Clock", 15)],
    "Books": [("Python Basics", 20), ("Data Science Guide", 32), ("Urdu Poetry", 10), ("Novel", 12)],
}
products = []
pid = 1
for cat, items in catalog.items():
    for n, p in items:
        products.append((pid, n, cat, float(p)))
        pid += 1
cur.executemany("INSERT INTO products VALUES (?,?,?,?)", products)

orders, items = [], []
item_id = 1
for oid in range(1, 2001):
    cust = random.randint(1, 300)
    d = start + timedelta(days=random.randint(30, 700))
    status = random.choices(["delivered", "cancelled", "returned"], [0.85, 0.09, 0.06])[0]
    orders.append((oid, cust, d.isoformat(), status))
    for _ in range(random.randint(1, 4)):
        items.append((item_id, oid, random.randint(1, len(products)), random.randint(1, 3)))
        item_id += 1
cur.executemany("INSERT INTO orders VALUES (?,?,?,?)", orders)
cur.executemany("INSERT INTO order_items VALUES (?,?,?,?)", items)

con.commit()
for t in ["customers", "products", "orders", "order_items"]:
    print(t, cur.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0], "rows")
con.close()
print("Created", path)
