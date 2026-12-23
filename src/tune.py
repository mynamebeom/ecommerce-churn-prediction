from hashlib import sha256
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, recall_score, precision_score, precision_recall_curve, roc_auc_score

from src.db_config import get_database_url
from src.train import FIXED_MODEL_PARAMS, ap_metric


def _get_db_url(config_path: str = "config/config.yaml") -> str:
    """PostgreSQL Optuna Storage URL 생성"""
    return get_database_url(config_path).render_as_string(hide_password=False)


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
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15,log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "num_leaves": trial.suggest_int("num_leaves", 15, 1023),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, neg_pos_ratio, log=True),
        }

        model = lgb.LGBMClassifier(**FIXED_MODEL_PARAMS, **params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric=ap_metric,
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
        )
        preds = model.predict_proba(X_val)[:, 1]
        return average_precision_score(y_val, preds)

    # Changing the search space or objective requires a new protocol version.
    signature = sha256(b"repurchase_180d_ap_v2")
    signature.update(lgb.__version__.encode())
    signature.update(json.dumps(FIXED_MODEL_PARAMS, sort_keys=True).encode())
    for dataset in (X_train, y_train, X_val, y_val):
        signature.update(str(dataset.shape).encode())
        signature.update(pd.util.hash_pandas_object(dataset, index=True).to_numpy().tobytes())
    for frame in (X_train, X_val):
        signature.update(frame.columns.to_series().to_json().encode())
        signature.update(frame.dtypes.astype(str).to_json().encode())

    study = optuna.create_study(
        study_name=f"repurchase_180d_lgbm_{signature.hexdigest()}",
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

    thresholds = np.arange(0.001,0.4,0.001)
    precision_scores = []
    recall_scores = []
    f1_scores = []
    best_result = None
    roc_auc = roc_auc_score(y_val, val_probs)

    for threshold in thresholds:
        preds = (val_probs >= threshold).astype(int)

        precision = precision_score(y_val, preds, zero_division=0)
        recall = recall_score(y_val, preds, zero_division=0)
        f1 = f1_score(y_val, preds, zero_division=0)
        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)

        if recall >= 0.2 and (best_result is None or f1 > best_result["f1"]):
            best_result = {
                "threshold" : float(threshold),
                "f1" : float(f1),
                "precision" : float(precision),
                "recall" : float(recall),
                "roc_auc" : float(roc_auc)
            }

    if best_result is None:
        raise ValueError("검증 재현율 20%를 충족하는 임곗값이 없습니다.")

    print(
        f"🏆 Best threshold: {best_result['threshold']:.3f}"
    )
    print(
        f"Precision: {best_result['precision']:.4f}"
    )
    print(
        f"ROC-AUC: {best_result['roc_auc']:.4f}"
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

    precision, recall, _ = precision_recall_curve(y_val, val_probs)

    report_dir = Path("reports")
    report_dir.mkdir(exist_ok=True)

    figure, axes = plt.subplots(figsize=(8, 6))
    axes.plot(recall, precision, label="Precision-Recall curve")
    axes.axhline(
        y=float(np.mean(y_val)),
        color="gray",
        linestyle="--",
        label="Positive rate baseline",
    )
    axes.scatter(
        best_result["recall"],
        best_result["precision"],
        color="red",
        zorder=3,
        label=f"Best F1 with recall >= 20% ({best_result['threshold']:.3f})",
    )
    axes.set(
        xlabel="Recall",
        ylabel="Precision",
        title="Validation Precision-Recall Curve",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axes.grid(alpha=0.25)
    axes.legend()
    figure.savefig(
        report_dir / "validation_pr_curve.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(figure)

    figure, axes = plt.subplots(figsize=(9, 6))
    axes.plot(thresholds, precision_scores, label="Precision")
    axes.plot(thresholds, recall_scores, label="Recall")
    axes.plot(thresholds, f1_scores, label="F1-score")
    axes.axvline(
        best_result["threshold"],
        color="gray",
        linestyle="--",
        label=f"Best F1 with recall >= 20% ({best_result['threshold']:.3f})",
    )
    axes.set(
        xlabel="Threshold",
        ylabel="Score",
        title="Validation Metrics by Threshold",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axes.grid(alpha=0.25)
    axes.legend()
    figure.savefig(
        report_dir / "threshold_metrics.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(figure)

    for t in [0.01,0.1,0.2, 0.3, 0.4, 0.5]:
        preds = (val_probs >= t).astype(int)

        p = precision_score(y_val, preds, zero_division=0)
        r = recall_score(y_val, preds, zero_division=0)

        print(
            f"threshold={t:.2f}, "
            f"precision={p:.4f}, "
            f"recall={r:.4f}"
        )
