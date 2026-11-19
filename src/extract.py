import yaml
import pandas as pd
from sqlalchemy import create_engine

def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def extract_data_from_db(config_path: str = "config/config.yaml") -> pd.DataFrame:
    """PostgreSQL DB에서 원천 데이터를 로드합니다."""
    config = load_config(config_path)['db']
    
    connection_url = (
        f"postgresql://{config['user']}:{config['password']}@"
        f"{config['host']}:{config['port']}/{config['name']}"
    )
    engine = create_engine(connection_url)
    
    print("📥 DB에서 데이터를 추출 중입니다...")
    df = pd.read_sql(config['query'], engine)
    print(f"✅ 데이터 추출 완료! (Shape: {df.shape})")
    return df