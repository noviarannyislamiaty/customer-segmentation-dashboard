# Customer Segmentation Dashboard (RFM + KMeans)

Customer segmentation for **Kestrelwood Pantry Co.**, a *fictional* subscription
e-commerce brand that ships monthly pantry boxes. The brand, the customers and the orders are synthetic and generated
with a fixed seed. No real company data is used.

## Client problem

The marketing team sends the same discount email to all ~5,000 customers. They
can't tell which customers drive revenue, who is quietly lapsing, or where a
win-back budget pays off. They asked for:

- segments with business names (Champions, At Risk, ...), not "cluster 3"
- revenue share, CLV and churn risk for each segment
- an interactive dashboard they can open without installing anything
- an action plan per segment in Excel for the CRM team

## Solution

1. **Synthetic data** (`data/`): 4,887 customers and 61,200 orders (Jan 2024 to Dec 2025), seed 42.
   Each customer has a hidden persona that drives cadence, basket size, promo use and churn timing.
   The persona is used only for sanity checks, never as a feature.
2. **Features** as of the snapshot date 2025-10-01 (only orders before it are used):
   classic RFM + tenure, orders/month, average gap, discount rate, subscription share, category
   diversity, app share, and **overdue ratio** (= recency / the customer's own usual gap between orders).
3. **Scaling**: log1p on skewed features, then `StandardScaler`.
4. **Choosing k**: KMeans for k = 3..8. Silhouette picks the best k. The elbow (max distance to chord) is reported alongside.
5. **Naming segments**: each cluster's mean R/F/M/Tenure quintile profile is matched one-to-one
   (Hungarian algorithm) to 8 named prototypes, so labels are deterministic and never duplicated.
6. **KPIs**: revenue and revenue share (lifetime and last 90 days), AOV, a heuristic **churn-risk**
   score (logistic over overdue ratio), a margin-based **CLV estimate**
   (`annual margin x r / (1 + d - r)`, 38% margin, 10% discount, order rate shrunk toward the median
   for short-tenure customers) and **monthly cohort retention**.
7. **Validation on a holdout**: Oct to Dec 2025 orders are never used for features. They are used
   only to check whether the churn-risk score predicts who actually stops ordering.
8. **Outputs**: a self-contained Plotly HTML dashboard, an Excel action plan, static PNGs, CSV and JSON.

## Architecture

```
 data.py ──> data/transactions.csv, customers.csv   (seeded synthetic generator)
    │
 features.py   RFM + behavioral features @ snapshot ─> log1p + StandardScaler
    │
 clustering.py KMeans k=3..8 ─> silhouette (pick) + elbow (report)
    │
 labeling.py   cluster R/F/M/T profiles ─Hungarian─> business labels
    │
 kpis.py       churn risk, CLV, segment KPIs, cohort retention, holdout AUC
    │
 actions.py    rule-based playbook per segment (no LLM needed)
    │
 report.py ──> outputs/dashboard.html          (Plotly, plotly.js inlined, works offline)
           ──> outputs/segment_action_plan.xlsx (Action Plan, Segment KPIs, k Selection, Customers)
           ──> outputs/dashboard_screenshot.png, silhouette_elbow.png (matplotlib)
           ──> outputs/results.json, segment_kpis.csv, customer_segments.csv
 pipeline.py ties it together; __main__.py is the CLI
```

## How to run

```bash
python3 -m pip install -r requirements.txt
python3 run_demo.py                 # generate data + build all outputs (~40 s)
python3 -m custseg generate         # only regenerate data/
python3 -m custseg run              # only rebuild outputs/ from data/
python3 -m pytest -q                # 14 tests
```

Open `outputs/dashboard.html` in any browser. It has KPI tiles, a segment scatter, revenue
concentration, a cohort retention heatmap, silhouette/elbow charts, a KPI table and the action plan.
Every chart has hover tooltips.

## Measured demo results

Numbers come from `python3 run_demo.py` (seed 42) and are saved in `outputs/results.json`.

| Metric | Value |
|---|---|
| Customers / orders (total) / orders before snapshot | 4,887 / 61,200 / 52,972 |
| Silhouette by k = 3..8 | 0.399, 0.364, 0.375, **0.401**, 0.400, 0.372 |
| Chosen k (silhouette) / elbow k | 6 / 6 |
| Churn-risk score ROC AUC on next 90 days | **0.942** |
| Plain recency ROC AUC (baseline) | 0.955 |
| Adjusted Rand index vs. hidden personas | 0.677 |
| Revenue analysed | $3.58M |

| Segment | Customers | Customer share | Revenue share | Avg CLV | Avg churn risk | Observed 90-day churn |
|---|---|---|---|---|---|---|
| Champions | 1,339 | 27.4% | 61.7% | $1,776 | 0.15 | 8.4% |
| Potential Loyalists | 821 | 16.8% | 7.2% | $532 | 0.16 | 25.2% |
| New Customers | 675 | 13.8% | 2.5% | $902 | 0.15 | 7.8% |
| At Risk | 683 | 14.0% | 25.0% | $16 | 1.00 | 99.6% |
| Hibernating | 847 | 17.3% | 2.5% | $5 | 0.98 | 99.8% |
| Lost | 522 | 10.7% | 1.0% | $4 | 0.98 | 99.2% |

Main findings: 27% of customers (Champions) bring in 62% of revenue. The **At Risk** segment
(14% of customers, $897K lifetime revenue, 25% of the total) has almost stopped buying. It is the
win-back priority in the action plan.

## What is tested / limitations

**Tested (14 pytest tests):** the generator is deterministic and sized to the brief (50k+ orders);
data is consistent; features ignore post-snapshot orders and match hand calculations; RFM
scores and scaling are correct; `choose_k` recovers 3 known blobs; elbow detection works; segment
labels are unique and correct for clear profiles; churn risk and CLV behave monotonically; cohort
retention has the right shape and masks future months; the pipeline produces complete segments; churn risk beats AUC 0.85 on the holdout;
and every output file is written (the HTML loads no scripts from the network, the Excel file has the expected sheets, the PNG and JSON files are valid).

**Limitations, stated plainly:**
- The data is synthetic. Real data will be messier and the clusters less clean.
- I picked the clustering features (overdue ratio, orders/month, monetary, tenure, discount rate) by comparing a few feature sets on this data.
  With the raw RFM set, silhouette preferred k=3, which is too coarse to act on. On real data, re-check this choice.
- The silhouette scores for k=6 (0.401), k=7 (0.400) and k=3 (0.399) are almost tied. The elbow at k=6 and the
  business readability of the segments support the choice, but it is not a decisive result.
- Churn risk is a transparent heuristic, not a trained model. On this data, plain recency ranks
  slightly better (AUC 0.955 vs 0.942). The score's value is that it adjusts for each customer's own cadence and is easy to explain.
- CLV is a simple margin x retention formula, not a probabilistic model (BG/NBD, Gamma-Gamma).
  For lapsed segments it is close to zero by design.
- "Champions" also absorbs the hidden "loyal" persona. At this k the two were not separable.
- The action plan is a rule-based playbook. It has no LLM component, so no API key is needed.
- The HTML dashboard was checked structurally in tests (4 Plotly figures, no external scripts). I did not click through it in a browser during development.
