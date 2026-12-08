# E-Commerce Delivery Delay & Customer Dissatisfaction Predictor (Olist)

A two-stage, leak-free machine learning pipeline built on 96,456 orders across 9 relational tables from the Brazilian E-Commerce (Olist) dataset to flag high-risk orders at checkout before fulfillment breakdowns cause 1–2 star reviews.

## Key Results
* **2.25x Top-Decile Risk Concentration:** Flagging the top 10% highest-risk orders captures a **21.81%** 1–2 star review rate (vs. **9.67%** baseline) and an **8.28%** actual late delivery rate (vs. **5.22%** baseline).
* **Two-Stage Architecture:** Stage 1 predicts delivery delay probability (`pred_late_prob`) at checkout; Stage 2 combines `pred_late_prob` with product, route, and seller history to predict customer dissatisfaction.
* **Zero Data Leakage:** Enforced chronological 80/20 train/test splitting and strictly shifted (`.shift(1)`) rolling seller velocity features.
