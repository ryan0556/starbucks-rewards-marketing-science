# Starbucks Rewards Promotional Attribution, Offer Mechanics & RFM/ML Pipeline

An end-to-end data analysis and machine learning pipeline built on the **Starbucks Rewards 30-Day Mobile App Event Dataset** (`17,000` customers, `306,534` event logs, `10` promotional offers).

Rather than treating every `offer completed` record as a marketing success, this project reconstructs the chronological relationship between offer delivery, viewing, transactions, and completions to answer a practical question: **Do these promotions actually drive incremental net revenue, or are they subsidizing organic purchases that would have happened anyway?**

---

## 1. About the Dataset & Scope Limitations (No Hype)

The dataset (`data/raw/starbucks_rewards_data_pack.xlsx`) originates from the public Udacity / Starbucks capstone simulation covering a **30-day (`714-hour`) test window**:
- **`Profile` (`17,000` rows):** Customer ID, gender, age, membership start date (`became_member_on`), and annual income.
- **`Transcript` (`306,534` rows):** Event log recording `transaction` (`138,953`), `offer received` (`76,277`), `offer viewed` (`57,725`), and `offer completed` (`33,579`) with timestamps in hours (`0` to `714`).
- **`Portfolio` (`10` rows):** Offer catalog (`4` BOGO, `4` discount, `2` informational) with minimum spend hurdle (`difficulty`), `reward`, validity `duration` (days), and distribution channel flags (`web`, `email`, `mobile`, `social`).

### Key Structural Realities & Limitations in the Data
1. **Simulated Event Log & Unspecified Currency:** The numbers represent simulated units over a 30-day window without a specified currency symbol.
2. **Sentinel Missing Demographics (`age = 118`):** Exactly `2,175` customers (`12.79%`) have `age = 118`, which co-occurs 100% of the time with missing `gender` and `income`. Including `118` inflates mean age from `54.39` to `62.53` years (`+8.14` years bias).
3. **Logging Duplicates on Completions:** `Transcript` contains `397` exact duplicate rows—all occurring on `event = 'offer completed'`, which overstates recorded reward payouts by `1,997` units (`+1.21%`).
4. **Why `channels` Is Excluded from User-Level Behavioral Modeling:** In `Portfolio`, `email = 1` across all 10 offers (zero variance), and `Transcript` never logs *which* channel a user interacted with. While `mobile` and `social` explain why certain offers get seen (`View Rate`), they provide no customer-level behavioral signal and are intentionally excluded from the user-level predictive features.
5. **No Direct Foreign Key on Transactions:** `transaction` rows always have `offer_id = NULL`. Linking purchases to promotions requires reconstructing temporal validity windows `[time_received, time_received + duration * 24]`.

---

## 2. Core Findings: Promo Causality, Offer Mechanics & Send-Time Cadence

### A. Promotional Funnel Attribution (`03_offer_mechanics_revenue_scorecard.csv`)
Across the `61,042` reward-bearing offers (`BOGO` and `Discount`) sent during the 30-day period, reconstructing the chronological sequence (`Received` $\rightarrow$ `Viewed` $\rightarrow$ `Completed`) reveals four distinct outcomes:
- **Informed Completed (`23,677` / `38.79%` of sent):** The customer viewed the offer *before* reaching the spend hurdle.
- **Viewed but Abandoned (`19,034` / `31.18%` of sent):** The customer opened the offer, but the required spend hurdle (`difficulty`) or time window (`duration`) was too demanding.
- **Passive / Unviewed Completed (`9,954` / `16.31%` of sent — `29.60%` of all completions!):** The customer completed the spend requirement and received a free reward **without ever viewing the offer** (or viewed it *after* already completing it). This is pure margin leakage—subsidizing high-spending organic buyers.
- **Ignored / Unseen (`8,377` / `13.72%` of sent):** Never viewed and never completed.

### B. Resolving Simpson's Paradox in Promo vs. Non-Promo Spend
A naive pooled comparison across all `138,953` transactions makes in-promo transactions look smaller (`Mean = 11.13`, `Median = 6.17`) than non-promo transactions (`Mean = 14.53`, `Median = 11.63`).
- **Why this happens (Selection Bias):** `23.23%` of `Viewed_Abandoned` instances come from unprofiled `age = 118` accounts (who make tiny transactions around `3.5` units), whereas `Passive_Unviewed_Completed` instances come from high-income customers (`Mean Income = 70,824`, only `1.76%` unprofiled) who make large purchases outside viewed windows.
- **Within-Customer Paired Test (`n = 14,332` customers with both promo and non-promo purchases):** When comparing the *same* customer against their own baseline, in-promo Mean AOV edges up from `14.05` to **`14.19` units** (Wilcoxon signed-rank $p = 3.22 \times 10^{-4}$) and average transaction frequency rises from `4.49` to **`4.62` transactions**. Promotions work primarily by **accelerating visit frequency** to accumulate spend toward the threshold.

### C. Offer Mechanics Optimization: The "Enticement vs. Burden" Sweet Spot
By defining **Daily Spend Burden** ($\frac{\text{difficulty}}{\text{duration}}$) and **Generosity Ratio** ($\frac{\text{reward}}{\text{difficulty}}$), we can see which mechanics entice customers without overburdening them or leaking passive rewards:

| Offer Type | Difficulty | Reward | Duration (Days) | Daily Burden (`/day`) | View Rate (`%`) | Informed Conv (`%`) | Passive Share of Comp (`%`) | Viewer Abandonment (`%`) | Net Rev / Offer Sent |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Discount (Sweet Spot #1)** | **10** | **2** | **10** | **1.00** | **96.81%** | **61.58%** | **12.27%** | **29.27%** | **16.73** |
| **Discount (Sweet Spot #2)** | **7** | **3** | **7** | **1.00** | **96.17%** | **57.68%** | **14.62%** | **31.85%** | **12.16** |
| **BOGO (7-Day High)** | 10 | 10 | 7 | 1.43 | 87.73% | 34.34% | 28.69% | 51.58% | 9.66 |
| **BOGO (5-Day Moderate)** | 5 | 5 | 5 | 1.00 | 95.47% | 46.84% | 17.46% | 42.58% | 9.31 |
| **BOGO (5-Day Heavy Burden)** | 10 | 10 | 5 | **2.00** | 95.46% | 36.47% | 16.87% | **55.48%** | 8.60 |
| **Discount (7-Day Mid)** | 10 | 2 | 7 | 1.43 | 53.97% | 28.16% | 46.61% | 34.74% | 7.42 |
| **Discount (10-Day Heavy)** | 20 | 5 | 10 | **2.00** | 35.63% | **17.74%** | **60.47%** | 40.56% | 5.95 |
| **BOGO (Low Hurdle Leak)** | 5 | 5 | 7 | 0.71 | 54.42% | 27.81% | **50.96%** | 34.37% | 4.69 |

- **Why `1.00 unit/day` Discounts (`10/2/10d` and `7/3/7d`) win:** They give customers enough time (`7–10 days`) so abandonment stays low (`29%–32%`), keep the total hurdle (`7–10 units`) high enough that casual single-drink buyers don't trigger it accidentally (`Passive Share < 15%`), and only cost `2–3` units in reward margin instead of `5–10` units on BOGO.
- **Why `2.00 units/day` offers fail:** On `BOGO 10/10/5d`, `95.46%` view the offer, but **`55.48%` abandon it** because spending 10 units in 5 days is too steep. On `Discount 20/5/10d`, only `17.74%` complete it after viewing, while **`60.47%` of completions are passive subsidies** to heavy organic spenders.

### D. Optimal Send-Time Cadence (`04_campaign_wave_cadence_metrics.csv`)
All `76,277` offers were dispatched in 6 batch waves (`t = 0, 168, 336, 408, 504, 576` hours):
- **Waves 1–3 (`t = 0, 168, 336` — 7-Day Spacing):** Informed conversion peaks at **`32.47%`** in Wave 2 (`t = 168`), with low passive completions (`1,148`–`1,338`).
- **Waves 4–6 (`t = 408, 504, 576` — Compressed 3-to-4-Day Spacing):** Sending new waves only 3 days after the prior wave while 7-to-10-day offers are still active causes **Passive Unviewed Completions to jump by `+69%`** (up to `1,939` in Wave 4 and `1,972` in Wave 5) and drags Informed Conversion down to **`28.68%`** by Wave 6. Maintain at least a **7-day minimum cooldown** between promo drops per user.

---

## 3. Unsupervised RFM, Predictive Modeling & Prescriptive Policy

### A. Log-RFM $K$-Means Segmentation (`02_customer_rfm_and_ml_segments.csv`)
Across the `16,578` transacting customers (`422` customers had 0 transactions), applying $\ln(1 + X)$ + $Z$-score standardization prevents the `1,236` extreme outlier transactions (`> 41.01` units, up to `1,062.28`) from isolating a tiny 1% cluster. Evaluating $k = 2..6$ selects **$k = 4$ (`Silhouette = 0.2752`, `WSS = 19,562.6`)**:
1. **`ML-1: Champions (High-Value Loyalists)` (`5,038` / `30.39%`):** Avg `R = 1.12d`, `F = 13.30`, `M = 175.49` $\rightarrow$ drives **`49.80%` of total spend**.
2. **`ML-2: Core Regular Spenders` (`4,780` / `28.83%`):** Avg `R = 4.85d`, `F = 8.18`, `M = 147.37` $\rightarrow$ drives **`39.68%` of total spend** (Top 2 segments = `89.47%` of revenue).
3. **`ML-3: Active Light Buyers` (`3,527` / `21.28%`):** Avg `R = 1.49d`, `F = 6.14`, `M = 31.04` (`6.17%` of spend; `27.05%` unprofiled `age = 118`).
4. **`ML-4: At-Risk / Dormant Customers` (`3,233` / `19.50%`):** Avg `R = 7.70d`, `F = 3.46`, `M = 23.95` (`4.36%` of spend).

### B. Predictive Modeling Benchmarks (Honest Out-of-Sample Metrics)
1. **Model A — Informed Offer Completion Propensity (5-Fold CV, `n = 61,042`):**
   - **Baseline Logistic Regression:** `ROC-AUC = 0.7236` | `Accuracy = 67.03%` | `Brier Score = 0.2031`
   - **Non-Linear Polynomial/Interaction Model:** `ROC-AUC = 0.7682` | `Accuracy = 71.24%` | `Brier Score = 0.1881`
   - **Top Drivers (Standardized Log-Odds):** `difficulty` (`-1.738`), `is_bogo` (`-1.160`), `duration` (`+0.858`), `daily_burden` (`+0.839`), `generosity` (`+0.798`), `is_unprofiled` (`-0.777`), `tenure_days` (`+0.350`), and `income` (`+0.232`).
2. **Model B — Out-of-Time Spend Forecast (Days 1–20 [$t \le 480$] $\rightarrow$ Days 21–30 [$t > 480$], `n = 17,000`):**
   - **Raw Spend Target (`late_spend`):** `R² = 0.1160` (`MAE = 28.02`, `RMSE = 64.49`) — raw linear $R^2$ is low because random bulk-order outliers (`500–1,062` units) occur unpredictably in a 10-day window.
   - **Log-Spend Target (`log1p(late_spend)`):** **`R² = 0.3078`** and **Spearman Rank Correlation $\rho = 0.6098$** — 20-day history reliably ranks customer spend tiers (`D1` through `D10`) even when extreme single-ticket spikes are noisy.

### C. Prescriptive Offer Allocation Policy (`05_predictive_propensity_and_policy.csv`)
| Customer Uplift Quadrant | Customers (`%`) | Mean Conv Prob | Passive Completions | Prescribed Action |
| :--- | :---: | :---: | :---: | :--- |
| **High-Response Persuadable** | `5,671` (`33.4%`) | `57.0%` | `2,848` | Assign **Sweet-Spot Discount (`10/2/10d`, `1.0/day` burden)** |
| **Moderate Basket Stretcher** | `4,315` (`25.4%`) | `38.0%` | `1,681` | Assign **Moderate Discount (`7/3/7d`, `1.0/day` burden)** |
| **High-Abandonment / Low-Activity** | `3,751` (`22.1%`) | `22.0%` | `1,232` | **Informational or Micro-Hurdle Offer** (`7-day` minimum cadence) |
| **Unprofiled Light User (`age = 118`)** | `2,002` (`11.8%`) | `13.0%` | `137` | **Progressive Profiling (`25 Bonus Stars` to complete profile)** + `7/3/7d` |
| **Sure Thing (High Passive Risk)** | `1,261` (`7.4%`) | `49.0%` | **`4,056` (`40.7%` of all waste!)** | **Suppress BOGO/Discounts**; use non-discount VIP perks / informational |

---

## 4. Repository Structure

```text
starbucks-rewards-marketing-science/
├── README.md                                               # Project overview, methodology & empirical findings
├── requirements.txt                                        # Python dependencies
├── .gitignore                                              # Standard Python/Jupyter ignore rules
├── notebooks/
│   └── starbucks_rewards_intelligence_pipeline.ipynb       # Unified code-focused master notebook (with embedded plots)
├── reports/
│   └── Laporan_Analisis_Starbucks_Rewards_Portfolio.docx   # Full analytical report (Bahasa Indonesia)
├── figures/                                                # High-resolution 200 DPI diagnostic & ML plots
└── data/
    ├── raw/
    │   └── starbucks_rewards_data_pack.xlsx                # Original 3-sheet dataset (Profile, Transcript, Portfolio)
    └── outputs/
        ├── 01_merged_event_stream.csv                      # Deduplicated SQL LEFT JOIN event stream (306,137 rows)
        ├── 02_customer_rfm_and_ml_segments.csv             # Customer RFM + K-Means + Promo response table (16,578 rows)
        ├── 03_offer_mechanics_revenue_scorecard.csv        # Offer mechanics & net revenue scorecard (10 offers)
        ├── 04_campaign_wave_cadence_metrics.csv            # Campaign wave spacing & latency metrics (6 waves)
        └── 05_predictive_propensity_and_policy.csv         # Out-of-time forecast & prescriptive policy (17,000 rows)
```
