{{ config(
    materialized='table'
) }}

WITH silver_orders AS (
    SELECT * FROM {{ ref('stg_olist_silver') }}
),

ordered_orders AS (

    SELECT
        -- 어떤 컬럼이 필요할까?
        s.*,
        ROW_NUMBER() OVER (
            PARTITION BY s.customer_unique_id
            ORDER BY s.purchase_at, s.order_id
        ) AS order_seq

    FROM silver_orders s
),

first_orders AS(
    SELECT
        *
    FROM ordered_orders
    WHERE order_seq = 1 
),

prediction_base AS (
    SELECT
        f.*,
        f.delivered_at + INTERVAL '7 days' AS prediction_at
    FROM first_orders f
),


eligible_customers AS(
    
    SELECT 
        p.*
    FROM prediction_base p
    LEFT JOIN ordered_orders o
        ON p.customer_unique_id = o.customer_unique_id
        AND o.order_seq=2
    WHERE 
        o.purchase_at IS NULL
        OR o.purchase_at > p.prediction_at
),

dataset_boundary AS(
    SELECT 
        MAX(purchase_at) AS dataset_end
    FROM ordered_orders 
     
),

observable_customers AS(
    SELECT
        e.*
    FROM eligible_customers e
    CROSS JOIN dataset_boundary d   
    WHERE 
        e.prediction_at + INTERVAL '180 days' <= d.dataset_end
),

/* future_orders AS(
    SELECT 
        o.customer_unique_id,
        f.order_id,
        f.purchase_at
    FROM observable_customers o
    JOIN ordered_orders f   
        ON o.customer_unique_id=f.customer_unique_id
    WHERE 
        f.purchase_at > o.prediction_at 
), */ 

labels AS(
    SELECT 
        o.*,
        CASE  
            WHEN f.purchase_at IS NOT NULL
            AND f.purchase_at <= o.prediction_at + INTERVAL '180 days'
            THEN 1
            ELSE 0
        END AS repurchase_180d

    FROM observable_customers o

    LEFT JOIN ordered_orders f
        ON o.customer_unique_id = f.customer_unique_id
        AND f.order_seq=2
),

final_features AS (
    SELECT
        -- =====================================================
        -- 1. 식별자 / audit용 metadata
        --    모델 feature로는 사용하지 않음
        -- =====================================================
        l.customer_unique_id,
        l.order_id AS first_order_id,
        l.purchase_at AS first_purchase_at,
        l.delivered_at AS first_delivered_at,
        l.prediction_at,

        -- =====================================================
        -- 2. 고객 정보
        -- =====================================================
        l.customer_state,

        -- =====================================================
        -- 3. 첫 주문 규모 / 금액
        -- =====================================================
        l.item_count AS first_order_item_count,
        l.item_price_total AS first_order_item_price_total,
        l.freight_total_value AS first_order_freight_value,
        l.total_payment_value AS first_order_payment_value,

        -- =====================================================
        -- 4. 첫 주문 배송 경험
        -- =====================================================
        l.delivery_lead_time_days AS first_delivery_lead_time_days,
        l.delivery_delay_days AS first_delivery_delay_days,

        CASE
            WHEN l.delivery_delay_days > 0 THEN 1
            ELSE 0
        END AS first_delivery_delayed,

        -- =====================================================
        -- 5. 첫 주문 결제 특성
        -- =====================================================
        l.max_installments AS first_order_max_installments,
        l.is_credit_card AS first_order_is_credit_card,
        l.is_boleto AS first_order_is_boleto,

        -- =====================================================
        -- 6. prediction_at 시점에 이용 가능한 리뷰만 사용
        -- =====================================================
        CASE
            WHEN l.review_at <= l.prediction_at
            THEN l.review_score
            ELSE NULL
        END AS review_score_at_prediction,

        CASE
            WHEN l.review_at <= l.prediction_at
            THEN l.is_negative_review
            ELSE 0
        END AS is_negative_review_at_prediction,

        CASE
            WHEN l.review_at <= l.prediction_at
            THEN 1
            ELSE 0
        END AS has_review_at_prediction,

        -- =====================================================
        -- 7. Target
        -- =====================================================
        l.repurchase_180d

    FROM labels l
)

SELECT *
FROM final_features 