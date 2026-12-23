# E-Commerce Customer Repurchase Prediction

**첫 구매 경험을 기반으로 한 180일 이내 두 번째 구매 예측 및 고객 타겟팅 분석**

`Python` `PostgreSQL` `Docker` `dbt` `LightGBM` `Optuna` `SHAP`

## 1. Project Overview

본 프로젝트는 브라질 이커머스 플랫폼 Olist의 거래 데이터를 활용하여 고객의 첫 구매 경험을 분석하고, 향후 180일 이내 두 번째 구매 여부를 예측하는 End-to-End 데이터사이언스 프로젝트이다.
단순한 고객 행동 분류를 넘어 실제 비즈니스 환경에서 활용 가능한 미래 행동 예측 문제를 정의하고, 제한된 마케팅 자원 내에서 모델 기반 고객 타겟팅의 활용 가능성을 검토하고자 하였다.
산발적으로 나뉘어 있던 데이터 관련 지식을 하나의 End-To-End 프로젝트로 구성하여 전체 파이프라인에 대한 이해도를 높이며, 실무 경험을 쌓는 데 집중하였다.

**프로젝트 주요 목표**

- PostgreSQL과 dbt를 활용한 데이터 파이프라인 구축
- 예측 시점을 고려한 재구매 Target 및 Feature 설계
- Temporal Split 기반 미래 일반화 성능 검증
- 극심한 클래스 불균형을 고려한 머신러닝 모델링
- Optuna 기반 하이퍼파라미터 최적화 및 탐색 결과 분석
- Top-K 기반 고객 타겟팅의 비즈니스 활용 가능성 평가

## 2. Problem Definition

### 2.1 기존 고객 이탈 예측 문제의 한계

프로젝트 초기에는 고객의 마지막 구매 이후 경과 기간을 기반으로 이탈 여부를 정의하고, 이를 예측하는 모델을 구축하였으나, 해당 접근법은 미래의 고객 이탈을 예측하기보다 특정 시점에서 고객의 비활성 상태를 분류하는 문제에 가깝다는 한계가 있었다.
따라서 단순한 성능 지표 개선보다 실제 예측 목적에 부합하는 문제 정의가 선행되어야 한다고 판단하였다.


### 2.2 문제 재정의: 두 번째 구매 예측

Olist 데이터의 고객별 구매 이력을 분석한 결과, 다수의 고객이 단 한 번의 구매만 수행한 것으로 나타났다.
이에 기존 이탈 예측 문제를 다음과 같이 재정의하였다.
> 고객의 첫 구매 경험을 기반으로, 예측 시점 이후 180일 이내 두 번째 구매가 발생할 것인지 예측한다.

| 구분 | 정의 |
|---|---|
| 분석 단위 | 고객 |
| Prediction Point | 첫 주문 배송 완료 후 7일 |
| Target Window | 예측 시점 이후 180일 |
| Positive (1) | Target Window 내 두 번째 유효 구매 발생 |
| Negative (0) | Target Window 내 두 번째 유효 구매 미발생 |

Global Temporal Split을 적용하여, 실무 사용 시와 유사한 환경을 만들어 모델을 학습시킴으로서 미래 일반화 성능을 높이고자 하였다.

### 2.3 Prediction Timeline

```text
First Purchase
      │
      ▼
First Delivery
      │
      │ 7 Days
      ▼
Prediction Point
      │
      │ 180 Days
      ▼
Target Window End
```
예측 시점의 설정을 위하여, 배송 완료 후 7일 시점을 구매확정일자로 설정하여 해당 시점까지 작성된 고객 리뷰, 배송 경험을 Feature에 반영하였다.

또한 다음과 같은 조건을 적용하였다.

- 예측 시점 이전에 이미 두 번째 구매를 완료한 고객 제외
- 예측 시점 이후 생성된 리뷰 정보 제외
- 180일의 타깃 관측 기간을 확보할 수 없는 고객 제외

이를 통해 미래 정보의 Feature 유입을 방지하고, 관측 기간 부족에 따른 Right Censoring 문제를 완화하였다.

## 3. Dataset

본 프로젝트에서는 Kaggle에서 제공하는 Brazilian E-Commerce Public Dataset by Olist를 사용하였다.

- Dataset: [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
- 주문, 고객, 결제, 배송, 상품, 판매자 및 리뷰 관련 데이터 포함

데이터 전처리 및 Target 정의 이후 최종 모델링 데이터셋은 다음과 같다.

| 구분 | Count |
|---|---:|
| Total Samples | 49,921 |
| Negative | 49,112 |
| Positive | 809 |
| Positive Rate | 1.62% |
| Model Features | 15 |

전체 데이터 중 양성 클래스가 약 1.62%에 불과하여 극심한 클래스 불균형이 존재한다.

이러한 데이터 특성은 모델 학습 방식 및 성능 평가 지표를 결정하는 주요 요인으로 작용하였다.

## 4. System Architecture

```mermaid
flowchart TD
    A[Olist Raw CSV] --> B[Python Data Loading]
    B --> C[PostgreSQL Bronze Layer]
    C --> D[dbt Silver Layer]
    D --> E[dbt Gold Layer]
    E --> F[Python Extract and Transform]
    F --> G[Temporal Split]
    G --> H[Optuna HP Optimization]
    H --> I[LightGBM Training]
    I --> J[Threshold Tuning]
    J --> K[Model Evaluation]
    K --> L[Top-K Business Analysis]
    K --> M[SHAP Explainability]
```

Docker 기반 PostgreSQL 환경에서 원천 데이터를 관리하며, dbt를 활용하여 데이터 변환 과정을 계층화하였다.

이후 Python 기반 머신러닝 파이프라인을 연결하여 데이터 추출부터 모델 학습, 최적화 및 평가까지 일관된 흐름으로 수행할 수 있도록 구성하였다.

## 5. Data Engineering

### 5.1 Medallion Architecture

데이터의 가공 수준과 활용 목적에 따라 Bronze, Silver, Gold의 세 계층으로 데이터 파이프라인을 구성하였다.

| Layer | Description | Grain |
|---|---|---|
| Bronze | 원천 CSV 데이터 적재 | 원천 테이블별 상이 |
| Silver | 데이터 정제, 주문 정보 통합 | 주문 단위 |
| Gold | Feature 및 Target 생성 | 고객별 예측 샘플 단위 |

### 5.2 Bronze Layer

Python을 활용하여 Olist 원천 CSV 데이터를 PostgreSQL에 적재하였다.

원천 데이터의 구조를 최대한 유지하고, 이후 데이터 변환을 dbt 모델에서 수행하도록 설계하였다.

### 5.3 Silver Layer

주문 단위의 통합 데이터셋을 구축하기 위해 다음 작업을 수행하였다.

- 고객 및 주문 정보 결합
- 유효한 배송 완료 주문 필터링
- 주문 상품 및 결제 정보 집계
- 배송 소요 기간 및 배송 지연 기간 계산
- 주문별 리뷰 정보 정리

주문 상품 및 결제 데이터에서 발생할 수 있는 일대다 관계를 고려하여, 주문 단위로 집계한 후 통합하였다.

이를 통해 Silver Layer의 Grain을 주문 한 건으로 유지하였다.

### 5.4 Gold Layer

Silver Layer를 기반으로 모델 학습에 필요한 고객 단위 데이터셋을 생성하였다.

SQL Window Function을 활용하여 고객별 주문 순서를 정의하고, 첫 번째 주문을 기준으로 Feature와 Prediction Point를 구성하였다.

주요 처리 과정은 다음과 같다.

1. 고객별 주문 순서 정의
2. 첫 번째 유효 주문 추출
3. Prediction Point 생성
4. 재구매 예측 대상 고객 필터링
5. Target Window 관측 가능 여부 확인
6. 180일 내 두 번째 구매 여부에 따른 Target 생성
7. 예측 시점 기준 Feature 구성

Gold Layer의 최종 테이블은 `repurchase_180d`이며, Python 모델링 파이프라인의 입력 데이터로 사용된다.

## 6. Feature Engineering

고객의 첫 구매 경험을 나타내는 Feature를 중심으로 모델 입력 변수를 구성하였다.

| Category | Features |
|---|---|
| Customer | 고객 거주 지역 |
| Order | 상품 수량, 상품 금액, 결제 금액 |
| Delivery | 배송 소요 기간, 배송 지연, 배송 지연 여부 |
| Payment | 결제 수단, 할부 횟수 |
| Review | 리뷰 점수, 부정 리뷰 여부, 리뷰 존재 여부 |
| Derived | 상품 금액 대비 배송비 비율 |

배송비의 상대적인 부담을 반영하기 위해 다음 파생 변수를 추가하였다.

```python
freight_ratio = (
    first_order_freight_value
    / first_order_item_price_total
)
```

고객 식별자 및 주문 식별자는 모델 입력에서 제외하였다.

또한 절대적인 날짜 정보 대신 배송 소요 기간과 배송 지연 기간 등 구매 경험 자체를 나타내는 상대적인 시간 정보를 활용하였다.

리뷰 정보는 Prediction Point 이전에 확인 가능한 정보만 반영하도록 처리하였다.

## 7. Modeling Strategy

### 7.1 Temporal Holdout

실제 서비스 환경에서는 과거 데이터를 기반으로 미래 고객의 행동을 예측해야 한다.

이를 반영하기 위해 Random Split 대신 Prediction Point를 기준으로 데이터를 시간순으로 정렬한 후 Train, Validation, Test 데이터셋을 분할하였다.

```text
Past                                        Future

|---------- Train ----------|--- Val ---|--- Test ---|
             70%                 15%         15%
```

| Dataset | Samples | Positive |
|---|---:|---:|
| Train | 34,944 | 601 |
| Validation | 7,488 | 95 |
| Test | 7,489 | 113 |

각 데이터셋의 역할을 다음과 같이 구분하였다.

- Train: 모델 파라미터 학습
- Validation: 하이퍼파라미터 최적화, Early Stopping 및 Threshold 선택
- Test: 미래 시점에 대한 모델 일반화 성능 평가

### 7.2 Model Selection

정형 데이터의 비선형 관계와 변수 간 상호작용을 학습하기 위해 LightGBM을 사용하였다.

LightGBM의 범주형 변수 처리 기능을 활용하고, 소수 클래스의 학습 기여도를 조정을 위해 `scale_pos_weight`를 하이퍼파라미터 탐색에 포함하였다.

또한 Early Stopping을 적용하여 Validation 성능을 기반으로 최적의 Boosting Iteration을 선택하였다.

### 7.3 Evaluation Metric

전체 데이터 중 약 98.38%가 음성 클래스이므로, 모든 고객을 Negative로 분류하더라도 높은 Accuracy를 기록할 수 있다.

따라서 Accuracy 중심의 평가 대신 Average Precision(AP)을 Primary Metric으로 설정하였다.

| Metric | Purpose |
|---|---|
| Average Precision | 양성 고객에 대한 전체 순위 품질 평가 |
| ROC-AUC | 양성 및 음성 클래스 간 구분 능력 평가 |
| Precision | 예측 양성 중 실제 양성 비율 |
| Recall | 실제 양성 중 모델이 탐지한 비율 |
| F1-score | Precision과 Recall의 종합 평가 |
| Precision@K | 제한된 타겟팅 범위 내 재구매 고객 비율 |
| Lift@K | 무작위 고객 선택 대비 타겟팅 효율 |

Average Precision을 기반으로 모델의 Ranking 성능을 평가한 이후 Threshold Tuning을 수행하였다.

## 8. Hyperparameter Optimization

### 8.1 Optimization Objective

Optuna를 활용하여 Validation Average Precision을 최대화하는 하이퍼파라미터 조합을 탐색하였다.

```python
def objective(trial):
    # Hyperparameter sampling
    # LightGBM training
    # Validation prediction

    return average_precision_score(y_val, val_probs)
```

주요 탐색 파라미터는 다음과 같다.

- `learning_rate`
- `max_depth`
- `num_leaves`
- `subsample`
- `colsample_bytree`
- `scale_pos_weight`

Optuna Study를 PostgreSQL에 저장하여 실험 결과를 누적 관리하고, Optuna Dashboard를 활용하여 탐색 양상을 분석하였다.

### 8.2 Hyperparameter Analysis

단순히 Best Trial을 선택하는 것에 그치지 않고, 각 시각화 자료를 기반으로 탐색 공간을 분석하였다.

| Visualization | Analysis Purpose |
|---|---|
| Optimization History | Trial 증가에 따른 성능 개선 양상 확인 |
| Parameter Importance | 목적함수 변화와 관련된 주요 파라미터 파악 |
| Slice Plot | 각 파라미터의 고성능 영역 탐색 |
| Parallel Coordinate | 고성능 Trial의 파라미터 조합 분석 |

초기 탐색에서는 `colsample_bytree`가 상대적으로 높은 중요도를 나타내었다.

Slice Plot과 Parallel Coordinate를 분석한 결과, 높은 Validation AP를 기록한 Trial들이 기존 탐색 범위의 하한인 0.6 부근에 분포하는 경향을 확인하였다.

이에 탐색 범위를 다음과 같이 확장하였다.

| Hyperparameter | Initial Range | Extended Range |
|---|---|---|
| colsample_bytree | 0.6–1.0 | 0.4–1.0 |
| max_depth | 4–8 | 4–10 |

추가 탐색을 통해 기존 범위 밖에서도 높은 Validation AP를 기록하는 조합이 존재함을 확인하였다.

다만 이러한 결과는 파라미터 간 상호작용이 반영된 관측 결과이므로, 개별 파라미터의 독립적인 인과 효과로 해석하지 않았다.

**1. Optimization History**
![OPTUNA History](reports/optuna/opt_history.png)
Optuna를 활용하여 Validation Average Precision을 최대화하는 하이퍼파라미터 조합을 탐색하였다. 실험 과정에서는 Optimization History, Parameter Importance, Slice Plot, Parallel Coordinate Plot을 통해 탐색 결과를 분석하였다.

최종 Study에서 완료한 Trial은 150개이다. 누적 최고 Validation AP는 50회 시점에 0.03574, 100회 시점에 0.03636이었으며, Trial #145에서 **0.03894**를 기록하였다.

**2. Parameter Importance**
![OPTUNA HP Importance](reports/optuna/hp_importance.png)
150개 Trial의 파라미터로 Validation AP를 예측하는 랜덤 포레스트(트리 500개, random_state=42)를 학습하였다. 불순도 감소량 기준 중요도는 `subsample`(0.272), `scale_pos_weight`(0.215), `max_depth`(0.170), `colsample_bytree`(0.150) 순이었다. 이 수치는 탐색한 조합에 따라 달라지며 개별 파라미터의 인과 효과를 뜻하지 않는다.

**3. Slice Plot**
![OPTUNA Slice Plot - Colsample_bytree](reports/optuna/slice_colsample.png)
Validation AP 상위 10개 Trial의 `colsample_bytree`는 0.479~0.558에 분포했다. 최고 점수를 기록한 Trial의 값은 0.531로, 초기 탐색 하한인 0.6보다 낮았다.

**4. Parallel Coordinate Plot**
![OPTUNA Parallel Coordinate](reports/optuna/parallel_coor.png)
최종 Trial #145의 설정은 `learning_rate=0.02144`, `max_depth=10`, `num_leaves=518`, `scale_pos_weight=1.643`, `subsample=0.854`, `colsample_bytree=0.531`이었다. 이 조합으로 학습한 모델은 81번째 반복에서 가장 높은 Validation AP를 기록하였다.

### Hyperparameter Optimization Analysis



**5. Generalization Limitation**

마지막 50회 탐색에서 Validation AP는 0.03636에서 0.03894로 상승했으나, Test AP는 0.0243에서 0.0193으로 하락하였다.

따라서 하이퍼파라미터 탐색을 통해 특정 Validation 구간의 성능을 개선할 수 있었지만, 이러한 개선이 미래 Test 데이터에 대한 일반화 성능 향상을 보장하지는 않았다. 동일한 Validation 구간에 대한 반복적인 모델 선택과 시점별 데이터 특성의 차이가 영향을 주었을 가능성이 있으며, 추후 다중 시간 구간 검증이 필요하다.

### 8.3 Optimization Results

하이퍼파라미터 탐색 과정에서 다음과 같은 성능 변화가 관측되었다.

| Experiment | Validation AP | Test AP |
|---|---:|---:|
| Initial Tuning | 0.0305 | 0.0222 |
| Extended Search 1 | 0.0313 | 0.0198 |
| Extended Search 2 | 0.0316 | 0.0196 |
| 행 샘플링 활성화 전 | 0.03565 | 0.0189 |
| 행 샘플링만 활성화 | 0.02564 | 0.0197 |
| 재탐색 50회 | 0.03574 | 0.0206 |
| 재탐색 100회 | 0.03636 | 0.0243 |
| **최종 모델 (150회)** | **0.03894** | **0.0193** |

초기 모델에서는 `subsample_freq=0`으로 행 샘플링이 꺼져 있었다. 다른 조건을 고정하고 이 값을 1로 바꾸자 최적 반복 횟수가 59회에서 395회로 바뀌었다. 이후 행 샘플링을 활성화한 상태로 Optuna 탐색을 다시 진행하였다.

재탐색 100회 시점의 모델에서 클래스 가중치만 8개 값으로 바꾼 [통제 실험](reports/scale_pos_weight_control.csv)에서는 4개 모델의 Test F1이 0이었다. 다른 파라미터를 가중치별로 재최적화하지 않았으므로 이 결과는 당시 조합에 한정된다.

최종 모델은 Validation AP를 기준으로 선택하였다. Test AP가 가장 높았던 100회 시점과는 차이가 있었다.

## 9. Model Evaluation

### 9.1 Ranking Performance

최종 모델의 Ranking 성능을 Average Precision과 ROC-AUC를 통해 평가하였다.

| Metric | Validation | Test |
|---|---:|---:|
| Positive Rate | 0.0127 | 0.0151 |
| Average Precision | 0.0389 | 0.0193 |
| ROC-AUC | 0.5399 | 0.5613 |

Test 데이터의 양성 클래스 비율인 약 0.0151을 AP 기준선으로 설정하였다.

최종 모델은 Test AP 0.0193을 기록하여 기준선 대비 약 1.28배의 AP를 나타내었다.

다만 Validation 대비 Test 성능이 하락하였으며, ROC-AUC 역시 무작위 순위화 기준인 0.5에 가까운 값을 보였다.

이를 통해 첫 구매 경험만을 기반으로 장기 재구매 여부를 예측하는 데 제한적인 예측력이 존재함을 확인하였다.

### 9.2 Threshold Tuning

하이퍼파라미터를 고정한 이후 Validation 데이터의 예측 점수를 기반으로 Threshold Tuning을 수행하였다.

동일한 모델에서 0.001부터 0.399까지 0.001 간격으로 탐색하였다. Validation F1만 최대화하면 임곗값 0.113에서 검증 고객 9명 중 3명을 맞혔지만, Test에서는 16명을 선정해 한 명도 맞히지 못했다.

소수의 적중 사례에 대한 의존도를 줄이기 위해 Validation Recall이 20% 이상인 후보 중 F1이 가장 높은 임곗값을 선택하였다.

| Metric | Validation | Test |
|---|---:|---:|
| Threshold | 0.027 | 0.027 |
| 양성 예측 고객 | 1,733 | 1,721 |
| 실제 재구매 포착 | 28 / 95 | 35 / 113 |
| Precision | 0.0162 | 0.0203 |
| Recall | 0.2947 | 0.3097 |
| F1-score | 0.0306 | 0.0382 |

제약을 적용한 뒤 Validation F1은 0.0577에서 0.0306으로 낮아졌고 Test F1은 0에서 0.0382로 높아졌다. Test에서 실제 재구매 고객의 30.97%를 찾았지만 선정한 고객 중 1,686명은 재구매하지 않았다.

![Validation Precision-Recall Curve](reports/validation_pr_curve.png)

![Validation Precision, Recall, and F1-score by threshold](reports/threshold_metrics.png)

## 10. Business Application

### 10.1 Top-K Customer Targeting

모델의 전체적인 분류 성능과 별개로, 제한된 마케팅 자원 내에서 재구매 가능성이 높은 고객을 선별하는 용도로 활용할 수 있는지 검토하였다.

고객별 재구매 예측 점수를 내림차순으로 정렬하고, 상위 K% 고객을 타겟팅 대상으로 정의하였다.

```text
Customer Repurchase Scores
            ↓
    Descending Ranking
            ↓
     Select Top K%
            ↓
 Precision / Recall / Lift
```

### 10.2 Evaluation Metrics

**Precision@K**

선택된 상위 K% 고객 중 실제 재구매 고객의 비율

**Recall@K**

전체 실제 재구매 고객 중 상위 K% 타겟팅을 통해 포착한 고객의 비율

**Lift@K**

상위 K% 고객의 실제 재구매율을 전체 고객의 재구매율로 나눈 값

### 10.3 Targeting Results


| Targeting Scope | Target Customers | Precision@K | Recall@K | Lift@K |
|---|---:|---:|---:|---:|
| Top 1% | 75 | 1.33% | 0.88% | 0.88x |
| Top 5% | 375 | 1.87% | 6.19% | 1.24x |
| Top 10% | 749 | 2.67% | 17.70% | 1.77x |
| Top 20% | 1,498 | 2.20% | 29.20% | 1.46x |

비교한 네 구간 중 Top 10%의 Lift가 1.77배로 가장 높았다. 749명 중 20명이 재구매해 전체 Test 재구매율 1.51%보다 높은 2.67%를 기록하였다.

Top 1%에서는 75명 중 1명만 재구매해 전체 평균을 밑돌았다. 선정 범위를 Top 10%에서 Top 20%로 확대하면 749명을 추가로 선정해 재구매 고객 13명을 더 찾았다.

본 분석은 전체 고객에 대한 분류 정확도뿐만 아니라, 제한된 타겟팅 범위에서 모델이 실제 재구매 고객을 얼마나 효율적으로 선별할 수 있는지를 평가하기 위해 수행하였다.

다만 재구매 가능성이 높은 고객을 식별하는 것과 마케팅 활동으로 인해 추가적인 재구매가 발생하는 고객을 식별하는 것은 서로 다른 문제이다.

따라서 실제 캠페인의 인과적 효과 및 ROI를 측정하기 위해서는 A/B Test나 Uplift Modeling 등의 추가적인 접근이 필요하다.

## 11. Model Explainability

SHAP을 활용하여 모델이 고객의 재구매 가능성을 예측하는 과정에서 각 Feature가 미치는 영향을 분석한다.

주요 분석 관점은 다음과 같다.

- 전체 Feature의 상대적인 중요도
- Feature 값에 따른 재구매 예측 점수 변화
- 개별 고객의 예측 결과에 대한 설명

![SHAP Summary Plot](reports/shap_summary.png)
![SHAP Waterfall Plot](reports/shap_waterfall_sample0.png)

### SHAP Interpretation

최종 모델의 Test 데이터에서 재구매 비율을 유지해 500명을 층화 추출하였다(`random_state=42`). 평균 절대 SHAP 값은 `first_delivery_lead_time_days`(0.112), `first_order_freight_value`(0.087), `first_order_payment_value`(0.074), `customer_state`(0.071) 순으로 컸다.

Waterfall Plot의 첫 표본에서는 `customer_state`가 모델 원점수를 약 0.106 높였고, `first_order_freight_value`는 약 0.075 낮췄다. 이 값은 로그 오즈 단위이며, 각 변수가 실제 재구매 행동에 미치는 인과 효과를 뜻하지 않는다.

## 12. Limitations & Future Work

### 12.1 Class Imbalance and Sample Size

전체 49,921개 샘플 중 양성 클래스는 809개이며, 실제 학습에 사용된 양성 샘플은 601개이다.

제한된 양성 표본 수는 모델이 안정적인 재구매 패턴을 학습하는 데 어려움을 발생시킬 수 있으며, 평가 지표 역시 소수의 양성 샘플 순위 변화에 민감할 수 있다.

### 12.2 Limited Predictive Information

본 프로젝트는 첫 주문의 결제, 배송 및 리뷰 정보를 중심으로 180일 이후까지의 고객 행동을 예측한다.

고객의 구매 의도, 플랫폼 방문 이력, 상품 탐색 행동 및 마케팅 접촉 정보 등의 데이터가 존재하지 않아 활용 가능한 예측 정보가 제한적이다.

또한 E-Commerce의 특성상, 블랙 프라이데이 등의 연례 행사가 월별로 분포되어 있는 점을 고려한 데이터 엔지니어링을 진행하기에 데이터의 전체 표본 자체가 부족하다는 한계가 존재하였다.

### 12.3 Temporal Generalization

최종 탐색에서 Validation AP가 개선되었지만 Test ROC-AUC는 0.6222에서 0.5613으로 하락하였다. 같은 Test 구간을 여러 차례 확인하고 임곗값 선정 방식도 조정했으므로, 개선 효과는 독립적인 미래 구간에서 다시 검증해야 한다.

단일 Temporal Holdout을 활용한 반복 최적화로 인해 Validation 구간에 대한 선택 과적합이 발생했을 가능성이 있으며, 시점별 데이터 분포 변화 역시 추가적으로 검증할 필요가 있다.

### 12.4 Future Work

- 상품 카테고리 및 판매자 관련 Feature 추가
- 단순 모델과 LightGBM 간 Baseline 성능 비교
- Expanding Window 기반 Temporal Cross-Validation 적용
- 180일 Target Window를 고려한 Purged Temporal Validation
- 추가적인 독립 평가 구간 확보
- Probability Calibration 검토
- Uplift Modeling 기반 마케팅 효과 예측

## 13. Getting Started

### Prerequisites

- Python
- Docker & Docker Compose
- PostgreSQL
- dbt-postgres

### Step 1. Clone Repository

```bash
git clone [REPOSITORY_URL]
cd [REPOSITORY_NAME]
```

### Step 2. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 3. Start PostgreSQL

```bash
cp .env.example .env
```

`.env`의 `DB_PASSWORD`에 새 로컬 암호를 설정한 뒤 PostgreSQL을 시작한다.

```bash
docker compose up -d
```

기존 PostgreSQL 볼륨을 재사용하는 경우 `.env` 변경만으로 DB 계정의 암호는 바뀌지 않는다.

### Step 4. Prepare Raw Data

Kaggle에서 Olist 데이터셋을 다운로드한 후 `data/raw/` 디렉터리에 저장한다.

### Step 5. Load Bronze Data

```bash
python -m src.data.load_bronze
```

### Step 6. Build dbt Models

```bash
python -m dotenv run --no-override -- dbt debug --project-dir dbt --profiles-dir dbt
python -m dotenv run --no-override -- dbt build --project-dir dbt --profiles-dir dbt
```

`dbt/profiles.yml`의 `repurchase_180d` 프로필은 `.env`와 같은 DB 접속 변수를 사용한다. `dbt build`는 모델 생성 후 키와 타깃 값에 대한 데이터 테스트를 실행한다.

### Step 7. Run Machine Learning Pipeline

```bash
python main.py
```

기본 실행은 `config/best_params.json`을 읽어 모델을 학습하고 Validation에서 임곗값을 다시 선택한다. 최종 평가표와 SHAP 이미지는 Trial #145의 파라미터로 학습한 모델을 기준으로 작성하였다.

하이퍼파라미터 튜닝 및 Threshold Tuning 실행 여부는 `main.py`의 파이프라인 설정을 통해 제어할 수 있다. Threshold Tuning을 끄면 `config/best_threshold.json`의 기존 임곗값을 재사용한다.

```python
run_pipeline(
    run_tuning=False,
    run_threshold_tuning=True
)
```

### Step 8. Model Explainability

```bash
python -m src.explain
```

## 14. Repository Structure

프로젝트 루트에서 명령을 실행한다. `data/`는 Git에서 제외되며, 원본 CSV는 `data/raw/`에 두고 `main.py`가 테스트 데이터를 `data/processed/`에 저장한다. 아래 구조도에서는 빈 dbt 디렉터리를 생략했다.

```text
ecommerce-churn-prediction/
├── .env.example
├── .gitignore
├── README.md
├── config/
│   ├── best_params.json
│   ├── best_threshold.json
│   └── config.yaml
├── data/
│   ├── processed/
│   └── raw/
├── dbt/
│   ├── .gitignore
│   ├── dbt_project.yml
│   ├── models/
│   │   ├── marts/
│   │   │   └── repurchase_180d.sql
│   │   ├── schema.yml
│   │   └── staging/
│   │       ├── _sources.yml
│   │       └── stg_olist_silver.sql
│   └── profiles.yml
├── docker-compose.yml
├── main.py
├── models/
│   └── best_lgb_model.pkl
├── reports/
│   ├── optuna/
│   │   ├── hp_importance.png
│   │   ├── opt_history.png
│   │   ├── parallel_coor.png
│   │   └── slice_colsample.png
│   ├── shap_summary.png
│   ├── shap_waterfall_sample0.png
│   ├── threshold_metrics.png
│   └── validation_pr_curve.png
├── requirements.txt
└── src/
    ├── data/
    │   └── load_bronze.py
    ├── db_config.py
    ├── evaluate.py
    ├── explain.py
    ├── extract.py
    ├── lift.py
    ├── train.py
    ├── transform.py
    └── tune.py
```

## 15. Conclusion

본 프로젝트는 고객 이탈 예측 문제의 재정의에서 출발하여 데이터 파이프라인 구축, 시점 기반 Feature 및 Target 설계, 극심한 클래스 불균형을 고려한 모델링, 하이퍼파라미터 최적화 및 고객 타겟팅 분석까지 수행하였다.

최종 모델은 Test AP 0.0193과 ROC-AUC 0.5613을 기록하였다. 상위 10%의 재구매율은 전체 평균의 1.77배였으며, 임곗값 0.027을 적용하면 재구매 고객 113명 중 35명을 포착하였다. 다만 이때 정밀도는 2.03%에 그쳤다.

모델의 미래 일반화 성능은 제한적이었으며, 반복적인 하이퍼파라미터 최적화가 반드시 실제 예측 성능의 개선으로 이어지지 않음을 확인하였다.

이를 통해 데이터사이언스 프로젝트에서 모델 자체의 성능뿐만 아니라 문제 정의, 데이터의 정보량, 검증 방법 및 비즈니스 목적에 부합하는 평가 기준의 중요성을 확인할 수 있었다.
