import json
import optuna
import lightgbm as lgb
import yaml
import joblib
from sklearn.metrics import average_precision_score,f1_score, recall_score, precision_score, precision_recall_curve
import numpy as np
import matplotlib.pyplot as plt

# AP 를 early stopping의 기준으로 두기 위한 함수 
def ap_metric(y_true, y_pred):
    ap = average_precision_score(y_true, y_pred)
    return "average_precision", ap, True

def _get_db_url(config_path: str = "config/config.yaml") -> str:
    """PostgreSQL Optuna Storage URL 생성"""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["db"]
    password = cfg["password"].replace("#", "%23")
    return f"postgresql://{cfg['user']}:{password}@{cfg['host']}:{cfg['port']}/{cfg['name']}"


# =========================================================================
# 1. 모델 하이퍼파라미터 튜닝 (비정기 실행: 수십 분 소요)
# =========================================================================
def tune_hyperparameters(
    X_train, y_train, X_val, y_val,
    n_trials: int = 50,
    config_path: str = "config/config.yaml",
    save_path: str = "config/best_params.json"
):
    print("🎯 [Optuna] LightGBM 하이퍼파라미터 튜닝 시작...")
    db_url = _get_db_url(config_path)

    neg_pos_ratio=(
        (y_train ==0).sum()/
        (y_train ==1).sum()
    )

    def objective(trial):
        params = {
            "n_estimators": 1000,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15,log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "num_leaves": trial.suggest_int("num_leaves", 15, 1023),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, neg_pos_ratio, log=True),
            "random_state": 42,
            "verbose": -1,
            "metric":"None"
        }

        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_X=(X_val),
            eval_y=(y_val),
            eval_metric=ap_metric,
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
        )
        preds = model.predict_proba(X_val)[:, 1]
        return average_precision_score(y_val, preds)

    study = optuna.create_study(
        study_name="repurchase_180d_lgbm_params_tuning",
        storage=db_url,
        load_if_exists=True,
        direction="maximize"
    )
    study.optimize(objective, n_trials=n_trials)

    print(f"🏆 Best Validation Average Precision: {study.best_value:.4f}")
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(study.best_params, f, indent=4)
    print(f"✅ 최적 하이퍼파라미터 저장 완료: '{save_path}'")


#=========================================================================
#2. 임계값(Threshold) 단독 튜닝 (필요시 즉시 실행: 수 초 소요)
#=========================================================================
def tune_threshold(
    X_val, y_val,
    model_path: str = "models/best_lgb_model.pkl",
    output_path="config/best_threshold.json"
):
    print(f"🎯Validation set에서 threshold를 탐색합니다...")
    
    # 디스크에 저장된 최신 모델 아티팩트 직접 로드
    model = joblib.load(model_path)
    val_probs = model.predict_proba(X_val)[:, 1]

    thresholds = np.arange(0.01, 1.00, 0.01)

    best_result=None

    for threshold in thresholds:
        preds = (val_probs >= threshold).astype(int)

        precision = precision_score(
            y_val, preds, zero_division=0
        )

        recall = recall_score(
            y_val, preds, zero_division=0
        )

        f1 = f1_score(
            y_val, preds, zero_division=0
        )

        if best_result is None or f1>best_result["f1"]:
            best_result = {
                "threshold" : float(threshold),
                "f1" : float(f1),
                "precision" : float(precision),
                "recall" : float(recall),
            }

    print(
        f"🏆 Best threshold: {best_result['threshold']:.2f}"
    )
    print(
        f"Precision: {best_result['precision']:.4f}"
    )
    print(
        f"Recall: {best_result['recall']:.4f}"
    )
    print(
        f"F1: {best_result['f1']:.4f}"
    )

    with open(output_path, "w") as f:
        json.dump(best_result, f, indent=4)

    print(f"✅ Threshold 저장 완료: {output_path}")

    precision,recall,thresholds=precision_recall_curve(
        y_val,
        val_probs
    )

    plt.plot(recall,precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Validation Precision-Recall Curve")
    plt.show()

    for t in [0.2, 0.3, 0.4, 0.5, 0.56]:
        preds = (val_probs >= t).astype(int)

        p = precision_score(y_val, preds, zero_division=0)
        r = recall_score(y_val, preds, zero_division=0)

        print(
            f"threshold={t:.2f}, "
            f"precision={p:.4f}, "
            f"recall={r:.4f}"
        )
    

#optuna-dashboard postgresql://hobeom:zhdkffk3%23@localhost:5432/ecommerce_db
