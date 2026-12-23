from pathlib import Path

import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

def run_explain(data_path="data/processed/X_test.parquet", 
                target_path="data/processed/y_test.parquet",
                model_path="models/best_lgb_model.pkl", 
                report_dir="reports"):
    
    # 1. 파일에서 바로 로드 (DB 조회 X, 전처리 연산 X)
    model = joblib.load(model_path)
    X_test = pd.read_parquet(data_path)
    y_test = pd.read_parquet(target_path).squeeze()
    
    # 2. 대표성 확보를 위한 500건 층화 표본 추출 (CPU 100% 방지)
    X_sample, _, _, _ = train_test_split(
        X_test, y_test, train_size=500, stratify=y_test, random_state=42
    )

    # 3. SHAP 계산
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_sample)

    Path(report_dir).mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.tight_layout()
    plt.savefig(f"{report_dir}/shap_summary.png", dpi=300)
    plt.close()
    
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(shap_values[0], show=False)
    plt.tight_layout()
    plt.savefig(f"{report_dir}/shap_waterfall_sample0.png", dpi=300)
    plt.close()
    
    print("SHAP 분석 완료")

if __name__ == "__main__":
    run_explain()