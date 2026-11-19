from src.extract import extract_data_from_db
from src.transform import preprocess_and_split
from src.tune import tune_hyperparameters , tune_threshold
from src.train import train_and_save_model
from src.evaluate import evaluate_model
import os

def run_pipeline(run_tuning: bool = False,run_threshold_tuning: bool=False):
    # 1. 데이터 수집 [E]
    df = extract_data_from_db()
    
    # 2. 전처리 및 분할 [T]
    X_train, X_val, X_test, y_train, y_val, y_test = preprocess_and_split(df)

    os.makedirs("data/processed", exist_ok=True)
    X_test.to_parquet("data/processed/X_test.parquet")
    y_test.to_frame().to_parquet("data/processed/y_test.parquet")
    
    # 3. Optuna 튜닝 [ML] (필요 시 선택적 실행)
    if run_tuning:
        tune_hyperparameters(X_train, y_train, X_val, y_val)

   
    # 4. 모델 재학습 및 저장 [ML]
    train_and_save_model(X_train, y_train, X_val, y_val)

     # 4. 임곗값 튜닝 
    if run_threshold_tuning:
        tune_threshold(X_val, y_val)
        

    # 5. 모델 평가 및 SHAP 통한 설명 [XAI]
    evaluate_model(X_test,y_test)
    

if __name__ == "__main__":
    # Optuna 튜닝이 필요하면 run_tuning=True 로 변경
    run_pipeline(run_tuning=False,run_threshold_tuning=True)
    # 전처리 및 분할 완료 후, data/processed 폴더에 분할 데이터 저장
  

