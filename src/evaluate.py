import joblib
import json
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score
from src.lift import get_metrics_at_k  # <--- 분리된 lift.py에서 함수만 가져옴

def evaluate_model(X_test,
                    y_test, 
                    model_path: str = "models/best_lgb_model.pkl",
                    threshold_path:str = "config/best_threshold.json"):
    model = joblib.load(model_path)
    with open(threshold_path,"r") as f:
        best_threshold=json.load(f)["threshold"]


    test_probs = model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs>=best_threshold).astype(int)
    
    print("\n================ [ TEST SET EVALUATION REPORT ] ================")
    print(classification_report(y_test, test_preds, digits=4, zero_division=0))
    print(f"Test ROC-AUC Score: {roc_auc_score(y_test, test_probs):.4f}")
    print(f"Test set AP Score: {average_precision_score(y_test, test_probs):.4f}")
    
    for k in (1, 5, 10, 20):
        result = get_metrics_at_k(y_true=y_test, y_prob=test_probs, k_percent=k)
        print(
            f"Top {k}% ({result['target_count']:,} selected, "
            f"{result['tp_count']:,} repurchased) | "
            f"Precision@{k}: {result['precision_at_k']:.2%} | "
            f"Recall@{k}: {result['recall_at_k']:.2%} | "
            f"Lift@{k}: {result['lift_at_k']:.2f}x"
        )
