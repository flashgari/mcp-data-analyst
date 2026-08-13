#!/usr/bin/env python3
"""Generates a synthetic e-commerce sales dataset for the analytics tools
to run against. This is explicitly synthetic data, not sourced from any
real company -- generated deterministically from a fixed seed so the
dataset (and every number derived from it in the README) is reproducible.

Schema, chosen to be realistic enough to need real aggregation/grouping
logic without needing a warehouse to query it:

    customers(id, name, region, signup_date)
    products(id, name, category, unit_price)
    orders(id, customer_id, product_id, quantity, order_date, status)

Sizes and distributions (customer count, seasonal order volume, category
mix, a deliberate regional sales skew) are chosen to produce a dataset
where group-by and time-series queries actually reveal something, rather
than being uniformly random noise.

    python3 data/generate_dataset.py --seed 20260812 --output data/sales.db
"""

from __future__ import annotations

import argparse
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

REGIONS = ["West", "East", "Midwest", "South"]
REGION_WEIGHTS = [0.35, 0.30, 0.20, 0.15]  # West/East deliberately skewed higher

CATEGORIES = {
    "Electronics": (40.0, 900.0),
    "Home & Kitchen": (15.0, 250.0),
    "Sporting Goods": (10.0, 300.0),
    "Books": (8.0, 45.0),
    "Office Supplies": (3.0, 120.0),
}

PRODUCT_ADJECTIVES = ["Pro", "Max", "Lite", "Plus", "Studio", "Everyday", "Compact", "Deluxe"]
PRODUCT_NOUNS = {
    "Electronics": ["Headphones", "Speaker", "Monitor", "Charger", "Webcam", "Router"],
    "Home & Kitchen": ["Blender", "Kettle", "Lamp", "Cookware Set", "Air Fryer", "Vacuum"],
    "Sporting Goods": ["Yoga Mat", "Dumbbell Set", "Water Bottle", "Running Shoes", "Backpack"],
    "Books": ["Notebook Set", "Planner", "Field Guide", "Cookbook", "Atlas"],
    "Office Supplies": ["Desk Organizer", "Chair Cushion", "Monitor Stand", "Label Maker"],
}

FIRST_NAMES = ["Alex", "Jordan", "Sam", "Casey", "Riley", "Morgan", "Taylor", "Jamie", "Avery", "Quinn"]
LAST_NAMES = ["Chen", "Patel", "Garcia", "Kim", "Nguyen", "Smith", "Johnson", "Lee", "Brown", "Davis"]

ORDER_STATUSES = ["completed", "completed", "completed", "completed", "refunded", "cancelled"]


def build_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE customers (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            region TEXT NOT NULL,
            signup_date TEXT NOT NULL
        );
        CREATE TABLE products (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            category TEXT NOT NULL,
            unit_price REAL NOT NULL
        );
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL REFERENCES customers(id),
            product_id INTEGER NOT NULL REFERENCES products(id),
            quantity INTEGER NOT NULL,
            order_date TEXT NOT NULL,
            status TEXT NOT NULL
        );
        CREATE INDEX idx_orders_date ON orders(order_date);
        CREATE INDEX idx_orders_customer ON orders(customer_id);
        CREATE INDEX idx_orders_product ON orders(product_id);
        """
    )


def generate_customers(rng: random.Random, n: int, start: date, end: date) -> list[tuple]:
    span = (end - start).days
    rows = []
    for i in range(1, n + 1):
        name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        region = rng.choices(REGIONS, weights=REGION_WEIGHTS)[0]
        signup = start + timedelta(days=rng.randint(0, span))
        rows.append((i, name, region, signup.isoformat()))
    return rows


def generate_products(rng: random.Random) -> list[tuple]:
    rows = []
    pid = 1
    for category, (lo, hi) in CATEGORIES.items():
        for noun in PRODUCT_NOUNS[category]:
            name = f"{rng.choice(PRODUCT_ADJECTIVES)} {noun}"
            price = round(rng.uniform(lo, hi), 2)
            rows.append((pid, name, category, price))
            pid += 1
    return rows


def generate_orders(
    rng: random.Random, n: int, customer_ids: list[int], product_ids: list[int], start: date, end: date
) -> list[tuple]:
    span = (end - start).days
    rows = []
    for i in range(1, n + 1):
        # Seasonal skew: more orders in the back half of the range (Nov/Dec-style ramp).
        day_offset = int(span * (rng.random() ** 0.6))
        order_date = start + timedelta(days=day_offset)
        rows.append(
            (
                i,
                rng.choice(customer_ids),
                rng.choice(product_ids),
                rng.randint(1, 4),
                order_date.isoformat(),
                rng.choices(ORDER_STATUSES)[0],
            )
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--customers", type=int, default=500)
    parser.add_argument("--orders", type=int, default=8000)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "sales.db")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    start, end = date(2025, 1, 1), date(2026, 8, 1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        args.output.unlink()
    conn = sqlite3.connect(args.output)
    build_schema(conn)

    customers = generate_customers(rng, args.customers, start, end)
    products = generate_products(rng)
    orders = generate_orders(rng, args.orders, [c[0] for c in customers], [p[0] for p in products], start, end)

    conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", customers)
    conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", products)
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", orders)
    conn.commit()
    conn.close()

    print(f"Wrote {args.output}: {len(customers)} customers, {len(products)} products, {len(orders)} orders")


if __name__ == "__main__":
    main()
