import yaml
import pandas as pd
from sqlalchemy import create_engine
from src.db_config import get_database_url

def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def extract_data_from_db(config_path: str = "config/config.yaml") -> pd.DataFrame:
    """PostgreSQL DB에서 원천 데이터를 로드합니다."""
    config = load_config(config_path)['db']
    engine = create_engine(get_database_url(config_path))
    
    print("DB에서 데이터를 추출 중입니다...")
    try:
        df = pd.read_sql(config['query'], engine)
    finally:
        engine.dispose()
    print(f"데이터 추출 완료 (Shape: {df.shape})")
    return df
