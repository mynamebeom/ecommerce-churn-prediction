import json
import joblib
import lightgbm as lgb
from sklearn.metrics import average_precision_score

FIXED_MODEL_PARAMS = {
    "n_estimators": 1000,
    "random_state": 42,
    "metric": "None",
    "subsample_freq": 1,
    "verbosity": -1,
}


def ap_metric(y_true, y_pred):
    ap = average_precision_score(y_true, y_pred)
    return "average_precision", ap, True

def train_and_save_model(X_train, y_train, X_val, y_val, 
                         params_path: str = "config/best_params.json",
                         model_path: str = "models/best_lgb_model.pkl"):
    """저장된 최적 파라미터로 최종 모델을 재학습하고 .pkl 파일로 저장합니다."""
    print("🤖 Best Params 기반으로 최종 모델을 학습합니다...")
    
    with open(params_path, 'r', encoding='utf-8') as f:
        best_params = json.load(f)

        
    best_model = lgb.LGBMClassifier(
        **FIXED_MODEL_PARAMS,
        **best_params
    )

    best_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric=ap_metric,
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )

    # 5. Validation AP 확인
    val_prob = best_model.predict_proba(X_val)[:, 1]
    val_ap = average_precision_score(y_val, val_prob)

    print(f"📈 Validation AP: {val_ap:.4f}")
    print(f"🌳 Best iteration: {best_model.best_iteration_}")
    
    joblib.dump(best_model, model_path)
    print(f"✅ 학습 완료된 모델 객체가 '{model_path}'에 저장되었습니다.")