import os

import yaml
from dotenv import load_dotenv
from sqlalchemy.engine import URL


def get_database_url(config_path: str = "config/config.yaml") -> URL:
    load_dotenv()

    with open(config_path, "r", encoding="utf-8") as f:
        db_config = yaml.safe_load(f)["db"]

    return URL.create(
        "postgresql",
        username=os.getenv("DB_USER", db_config["user"]),
        password=os.environ["DB_PASSWORD"],
        host=os.getenv("DB_HOST", db_config["host"]),
        port=int(os.getenv("DB_PORT", db_config["port"])),
        database=os.getenv("DB_NAME", db_config["name"]),
    )
