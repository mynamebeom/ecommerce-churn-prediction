import numpy as np
import pandas as pd
from typing import Tuple
from sklearn.model_selection import train_test_split
from src.extract import load_config

def preprocess_and_split(df: pd.DataFrame, config_path: str = "config/config.yaml") -> Tuple:
    """피처 엔지니어링 수행 및 Train/Val/Test 세트로 분할합니다."""
    cfg = load_config(config_path)
    
    print("🧹 전처리 및 피처 엔지니어링을 진행합니다...")
    df = df.sort_values("prediction_at", kind="stable").reset_index(drop=True)
    # prediction_at으로 인덱스 초기화 (시간 순 정렬)
    # 1. 독립변수(X), 종속변수(y) 분리
    y = df[cfg['features']['target_col']]
    X = df.drop(columns=cfg['features']['drop_cols'])
        
    # 2. 피처 엔지니어링 - freight_ratio 
    X['freight_ratio']=(
        X['first_order_freight_value']
        /X['first_order_item_price_total'].replace(0,np.nan)
    )

    

    # 2. Train / Val / Test Split
    # stratify=y로, 랜덤으로 설정되어 있는 상황. prediction_at이라는 시간 정보가 존재하기에 시간 순서 기반 split을 사용하는 것이 좋아 보임. 
    split_cfg = cfg['split']
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, 
        test_size=split_cfg['test_size'], 
        shuffle=False
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, 
        test_size=split_cfg['val_size'], 
        shuffle=False
    )
  
    # 6. 범주형 피처 'category' 데이터 타입 변환
    for col in cfg['features']['categorical_cols']:
        X_train[col] = X_train[col].astype('category')
        X_val[col] = X_val[col].astype('category')
        X_test[col] = X_test[col].astype('category')
        
    print(f"✅ 데이터 분할 완료: Train({X_train.shape[0]}), Val({X_val.shape[0]}), Test({X_test.shape[0]})")
    return X_train, X_val, X_test, y_train, y_val, y_test