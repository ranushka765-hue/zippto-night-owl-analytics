



\# Zippto — Night Owl Analytics



\*\*Business performance, night-time demand and unit economics\*\*



An end-to-end analytics project built for India AI Open Round 2. It evaluates Zippto's night-time delivery performance, unit economics, city-level profitability and free-delivery experiment.



\## Project Objectives



\- Audit and clean the operational dataset.

\- Analyze day versus night business performance.

\- Calculate contribution margins using the provided cost assumptions.

\- Evaluate the free-delivery experiment statistically.

\- Publish an interactive, privacy-safe Streamlit dashboard.

\- Translate analytical findings into business recommendations.



\## Key Findings



| Metric | Result |

|---|---:|

| Cleaned delivered orders | 316,981 |

| Night order share since launch | 16.89% |

| Night average order value | ₹475.08 |

| Day average order value | ₹575.30 |

| Night on-time delivery | 80.31% |

| Day on-time delivery | 66.58% |

| Night contribution per order | -₹21.52 |

| Day contribution per order | ₹97.17 |

| Night repeat customer rate | 85.72% |

| Free-delivery night order frequency lift | +14.85% |

| Contribution difference per assigned user | -₹12.48 |



\## Business Recommendation



Free delivery increased night order frequency but reduced variable contribution per assigned user. The observed frequency lift alone does not justify a full rollout.



A targeted experiment with city-level profitability monitoring and revised delivery economics is recommended.



\## Project Structure



```text

zippto-night-owl-analytics/

├── dashboard/

│   └── app.py

├── data/

│   ├── public/

│   │   └── dashboard\_aggregates.csv

│   └── processed/

│       └── data\_quality\_audit.json

├── reports/

├── src/

├── requirements.txt

└── README.md

```



\## Run the Dashboard



Install dependencies:



```bash

pip install -r requirements.txt

```



Launch the application:



```bash

streamlit run dashboard/app.py

```



The dashboard reads the pre-aggregated public dataset at `data/public/dashboard\_aggregates.csv`.



\## Methodology



\- Night period: 00:00–04:00 IST.

\- Launch period: 28 September 2026 onwards.

\- Delivered orders are used for delivery performance analysis.

\- Duplicate order IDs and test orders are excluded.

\- Refunds are accounted for separately in net GMV.

\- Rider, packaging and night-store costs are included in contribution calculations.

\- Experiment results include confidence intervals and statistical tests.



\## Experiment Limitations



The assignment data supports a comparison between free-delivery and control groups. However, the available data alone does not independently establish that assignment was randomized. Results should therefore be interpreted with this limitation in mind.



The observed weekly frequency lift also declines over time, so long-term impact requires further validation.



\## Data Privacy



The public dashboard uses aggregated data. Raw datasets and customer-level processed files are excluded from this repository.



\## Technology Stack



Python · Pandas · NumPy · Streamlit · Plotly · Statistical Analysis



\## Project Description



Zippto — Night Owl Analytics analyzes night-time delivery demand, business performance and unit economics across four Indian cities. It evaluates a free-delivery experiment using statistical testing and contribution-margin analysis. An interactive Streamlit dashboard presents actionable insights through privacy-safe aggregate data.





