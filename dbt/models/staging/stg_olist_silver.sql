{{ config(
    materialized='view'
) }}

WITH orders AS (
    -- 1. 정상 배송 완료된 유효 주문만 필터링 및 리드타임/지연일수 계산
    SELECT
        order_id,
        customer_id,
        order_purchase_timestamp::timestamp AS purchase_at,
        order_delivered_customer_date::timestamp AS delivered_at,
        order_estimated_delivery_date::timestamp AS estimated_delivery_at,
        
        -- 실제 배송 소요 기간 (일 단위)
        ROUND(
            EXTRACT(EPOCH FROM (order_delivered_customer_date::timestamp - order_purchase_timestamp::timestamp)) / 86400::numeric, 
            2
        ) AS delivery_lead_time_days,
        
        -- 약속 대비 배송 지연 일수 (양수: 지연, 음수: 조기 배송)
        ROUND(
            EXTRACT(EPOCH FROM (order_delivered_customer_date::timestamp - order_estimated_delivery_date::timestamp)) / 86400::numeric, 
            2
        ) AS delivery_delay_days
    FROM {{ source('raw_olist', 'olist_orders_dataset') }}
    WHERE order_status = 'delivered'
      AND order_delivered_customer_date IS NOT NULL
      AND order_purchase_timestamp IS NOT NULL
      -- 시간 역전 오류 데이터(배송일이 구매일보다 앞서는 경우) 원천 차단
      AND order_delivered_customer_date::timestamp >= order_purchase_timestamp::timestamp
),

customers AS (
    -- 2. 분석의 고유 식별자인 customer_unique_id 확보
    SELECT
        customer_id,
        customer_unique_id,
        customer_city AS city,
        customer_state AS state
    FROM {{ source('raw_olist', 'olist_customers_dataset') }}
    WHERE customer_unique_id IS NOT NULL
),

items_agg AS (
    -- 3. 주문별 아이템 수 및 총 상품가/운임료 사전 집계 (Fan-out 방어)
    SELECT
        order_id,
        COUNT(order_item_id) AS item_count,
        SUM(price)::numeric(10, 2) AS item_price_total,
        SUM(freight_value)::numeric(10, 2) AS freight_total_value
    FROM {{ source('raw_olist', 'olist_order_items_dataset') }}
    GROUP BY order_id
),

payments_agg AS (
    -- 4. 주문별 결제 금액 및 결제 특성 집계 (Fan-out 방어)
    SELECT
        order_id,
        SUM(payment_value)::numeric(10, 2) AS total_payment_value,
        MAX(payment_installments) AS max_installments,
        MAX(CASE WHEN payment_type = 'credit_card' THEN 1 ELSE 0 END) AS is_credit_card,
        MAX(CASE WHEN payment_type = 'boleto' THEN 1 ELSE 0 END) AS is_boleto
    FROM {{ source('raw_olist', 'olist_order_payments_dataset') }}
    WHERE payment_value > 0
    GROUP BY order_id
),

reviews_agg AS (
    -- 5. 리뷰 타임스탬프 기록 
    SELECT
        order_id,
        review_score,
        review_answer_timestamp::timestamp AS review_at,

        CASE WHEN review_score <= 2 THEN 1 ELSE 0 END AS is_negative_review,
        ROW_NUMBER() OVER (
            PARTITION BY order_id 
            ORDER BY review_answer_timestamp::timestamp DESC NULLS LAST
        ) AS rn
    FROM {{ source('raw_olist', 'olist_order_reviews_dataset') }}
)

-- 6. 주문 단위(1 Row = 1 Order)로 결합된 최종 실버 뷰
SELECT
    o.order_id,
    c.customer_unique_id,
    c.city AS customer_city,
    c.state AS customer_state,
    o.purchase_at,
    o.delivered_at,
    o.estimated_delivery_at,
    o.delivery_lead_time_days,
    o.delivery_delay_days,
    COALESCE(i.item_count, 0) AS item_count,
    COALESCE(i.item_price_total, 0) AS item_price_total,
    COALESCE(i.freight_total_value, 0) AS freight_total_value,
    COALESCE(p.total_payment_value, 0) AS total_payment_value,
    COALESCE(p.max_installments, 1) AS max_installments,
    COALESCE(p.is_credit_card, 0) AS is_credit_card,
    COALESCE(p.is_boleto, 0) AS is_boleto,
    r.review_score,
    r.review_at,
    COALESCE(r.is_negative_review, 0) AS is_negative_review
FROM orders o
JOIN customers c ON o.customer_id = c.customer_id
LEFT JOIN items_agg i ON o.order_id = i.order_id
LEFT JOIN payments_agg p ON o.order_id = p.order_id
LEFT JOIN reviews_agg r ON o.order_id = r.order_id AND r.rn = 1