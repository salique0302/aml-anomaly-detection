# ⚡ AML Transaction Anomaly Detection

> **Financial Crime Detection · Unsupervised ML · India Market**  
> Python · scikit-learn · Pandas · Interactive HTML Dashboard

---

## 📌 Overview

End-to-end pipeline for detecting **suspicious financial transactions** using unsupervised ML (Isolation Forest + Local Outlier Factor) combined with a rule-based engine. Simulates real-world AML monitoring for 10,000 transactions with 5 distinct money laundering typologies.

---

## 🕵️ AML Typologies Simulated

| Typology | Description | Indicator |
|---|---|---|
| **Structuring (Smurfing)** | Transactions just below ₹10L reporting threshold | `amount ∈ [9.5L, 10L)` |
| **Rapid Fund Movement** | High-frequency cross-border transfers | `freq > 15/day + cross_border` |
| **Round Number Burst** | Large round-number transactions | `amount % 100,000 = 0 + amount > 5L` |
| **Dormant Reactivation** | Suddenly large activity on inactive accounts | `days_since_last > 90 + amount > 3L` |
| **Cross-Border Spike** | Unusual international transfer patterns | `is_cross_border + deviation > 4×` |

---

## 🤖 Detection Methods

### Rule-Based Engine (5 rules)
- Structuring threshold detection
- Rapid cross-border frequency
- Round number + large amount flag
- Dormant account reactivation
- Off-hours unusual deviation

### ML Models
- **Isolation Forest** — contamination=5%, 200 estimators
- **Local Outlier Factor** — k=20 neighbors
- Combined flag: either model triggers = flagged

---

## 📊 Detection Performance

| Metric | Value |
|---|---|
| **Recall** | **100%** — Every suspicious transaction caught |
| **Precision** | 51.9% — Acceptable FP rate for AML |
| **F1 Score** | 0.684 |
| **Flagging Rate** | 9.62% of all transactions |
| **True Positives** | 500 / 500 |

> **Note:** In AML, high recall is paramount — missing a true suspicious transaction (false negative) is far more costly than a false alarm. The 51.9% precision means each flagged case still requires analyst review.

---

## 🚀 How to Run

```bash
pip install pandas scikit-learn numpy
python aml_detection.py
# Open aml_dashboard.html in browser
```

---

## 🗂 Project Structure

```
project2-aml-anomaly-detection/
├── aml_detection.py        # Full ML pipeline
├── aml_dashboard.html      # Interactive dashboard
├── transactions.csv        # 10,000 simulated transactions
├── aml_dashboard_data.json # Processed output
└── README.md
```

---

*Built by Md Salique · AML Analytics Portfolio*
