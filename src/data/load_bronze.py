from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine

from src.db_config import get_database_url


REQUIRED_TABLES = (
    "olist_orders_dataset",
    "olist_customers_dataset",
    "olist_order_items_dataset",
    "olist_order_payments_dataset",
    "olist_order_reviews_dataset",
)


def load_bronze(raw_dir: Path = Path("data/raw")) -> None:
    csv_files = sorted(raw_dir.glob("*.csv"))
    missing = sorted(set(REQUIRED_TABLES) - {path.stem for path in csv_files})
    if missing:
        raise FileNotFoundError(f"Missing CSV files in {raw_dir}: {', '.join(missing)}")

    engine = create_engine(get_database_url())
    try:
        # PostgreSQL rolls back the whole refresh if any file fails to load.
        with engine.begin() as connection:
            for path in csv_files:
                frame = pd.read_csv(path)
                if frame.empty:
                    raise ValueError(f"No rows in {path}")
                # Keep existing table objects and dependent dbt views on reruns.
                frame.head(0).to_sql(
                    path.stem, connection, schema="public", if_exists="append", index=False
                )
                quoted_name = connection.dialect.identifier_preparer.quote_identifier(path.stem)
                connection.exec_driver_sql(f"TRUNCATE TABLE public.{quoted_name}")
                frame.to_sql(
                    path.stem, connection, schema="public", if_exists="append", index=False
                )
                print(f"Loaded {path.name}: {len(frame):,} rows")
    finally:
        engine.dispose()


if __name__ == "__main__":
    load_bronze()
