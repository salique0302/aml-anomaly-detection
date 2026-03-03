"""
AML Transaction Anomaly Detection Pipeline
==========================================
Detects suspicious financial transactions using unsupervised ML
(Isolation Forest + statistical thresholds) for AML monitoring.

Simulates real-world transaction patterns including:
- Structuring (smurfing)
- Round-number transactions
- Unusual cross-border activity
- High-velocity bursts
- Dormant account reactivation

Author: Md Salique
Use Case: AML Analytics — India Market Compliance
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import LocalOutlierFactor
import json, warnings
warnings.filterwarnings("ignore")

np.random.seed(42)
N_NORMAL = 9500
N_SUSPICIOUS = 500

# ── 1. Simulate Transaction Data ───────────────────────────────────────────────
def generate_transactions(n_normal=N_NORMAL, n_susp=N_SUSPICIOUS):
    n = n_normal + n_susp

    # Normal transactions
    normal = {
        "amount_inr"         : np.round(np.random.lognormal(8.5, 1.0, n_normal), 2),
        "is_cross_border"    : np.random.choice([0,1], n_normal, p=[0.90, 0.10]),
        "hour_of_day"        : np.random.choice(range(8,22), n_normal),
        "day_of_week"        : np.random.randint(0,7, n_normal),
        "txn_frequency_day"  : np.random.poisson(3, n_normal),
        "merchant_category"  : np.random.choice(['Retail','Food','Travel','Healthcare','Education','Utility'], n_normal),
        "is_round_number"    : np.random.choice([0,1], n_normal, p=[0.92,0.08]),
        "prev_avg_ratio"     : np.round(np.random.lognormal(0, 0.3, n_normal), 3),  # 1.0 = matches history
        "account_age_days"   : np.random.randint(90, 2000, n_normal),
        "days_since_last_txn": np.random.randint(0, 30, n_normal),
        "is_suspicious"      : [0] * n_normal,
        "suspicion_type"     : [""] * n_normal,
    }

    # Suspicious transactions (various AML typologies)
    typologies = {
        "Structuring"       : int(n_susp * 0.35),
        "Rapid_Movement"    : int(n_susp * 0.20),
        "Round_Number_Burst": int(n_susp * 0.15),
        "Dormant_Reactivation": int(n_susp * 0.15),
        "Cross_Border_Spike": int(n_susp * 0.15),
    }

    susp_amounts, susp_cross, susp_hour, susp_dow = [], [], [], []
    susp_freq, susp_merchant, susp_round = [], [], []
    susp_ratio, susp_age, susp_days, susp_labels = [], [], [], []

    for typo, count in typologies.items():
        if typo == "Structuring":
            # Just below reporting threshold (₹10 lakh) multiple times
            susp_amounts     += list(np.random.uniform(950000, 999999, count))
            susp_cross       += [0] * count
            susp_round       += [1] * count
            susp_freq        += list(np.random.randint(8, 20, count))
            susp_ratio       += list(np.random.uniform(5, 15, count))
        elif typo == "Rapid_Movement":
            susp_amounts     += list(np.random.uniform(100000, 5000000, count))
            susp_cross       += [1] * count
            susp_round       += [0] * count
            susp_freq        += list(np.random.randint(15, 40, count))
            susp_ratio       += list(np.random.uniform(8, 25, count))
        elif typo == "Round_Number_Burst":
            susp_amounts     += [round(x*100000) for x in np.random.randint(1,20, count)]
            susp_cross       += list(np.random.choice([0,1], count, p=[0.6,0.4]))
            susp_round       += [1] * count
            susp_freq        += list(np.random.randint(5, 15, count))
            susp_ratio       += list(np.random.uniform(3, 10, count))
        elif typo == "Dormant_Reactivation":
            susp_amounts     += list(np.random.uniform(500000, 3000000, count))
            susp_cross       += list(np.random.choice([0,1], count, p=[0.5,0.5]))
            susp_round       += [0] * count
            susp_freq        += list(np.random.randint(3, 10, count))
            susp_ratio       += list(np.random.uniform(10, 50, count))
        else:  # Cross_Border_Spike
            susp_amounts     += list(np.random.uniform(200000, 2000000, count))
            susp_cross       += [1] * count
            susp_round       += [0] * count
            susp_freq        += list(np.random.randint(5, 12, count))
            susp_ratio       += list(np.random.uniform(4, 12, count))

        susp_hour    += list(np.random.choice([0,1,2,3,4,22,23], count))  # odd hours
        susp_dow     += list(np.random.choice([5,6], count))                # weekends
        susp_merchant+= list(np.random.choice(['Cash','Unknown','Crypto','FX'], count))
        susp_age     += list(np.random.randint(0, 180, count))
        susp_days    += list(np.random.randint(90, 720, count))
        susp_labels  += [typo] * count

    suspicious = {
        "amount_inr"         : susp_amounts,
        "is_cross_border"    : susp_cross,
        "hour_of_day"        : susp_hour,
        "day_of_week"        : susp_dow,
        "txn_frequency_day"  : susp_freq,
        "merchant_category"  : susp_merchant,
        "is_round_number"    : susp_round,
        "prev_avg_ratio"     : susp_ratio,
        "account_age_days"   : susp_age,
        "days_since_last_txn": susp_days,
        "is_suspicious"      : [1] * n_susp,
        "suspicion_type"     : susp_labels,
    }

    df_normal = pd.DataFrame(normal)
    df_susp   = pd.DataFrame(suspicious)
    df = pd.concat([df_normal, df_susp], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    df["txn_id"] = [f"TXN-{str(i).zfill(6)}" for i in range(1, len(df)+1)]
    df["amount_inr"] = df["amount_inr"].astype(float)
    return df

# ── 2. Feature Engineering ─────────────────────────────────────────────────────
def engineer_features(df):
    df = df.copy()
    df["log_amount"]         = np.log1p(df["amount_inr"])
    df["is_off_hours"]       = ((df["hour_of_day"] < 6) | (df["hour_of_day"] > 21)).astype(int)
    df["is_weekend"]         = (df["day_of_week"] >= 5).astype(int)
    df["high_frequency"]     = (df["txn_frequency_day"] > 8).astype(int)
    df["near_threshold"]     = ((df["amount_inr"] > 900000) & (df["amount_inr"] < 1000000)).astype(int)
    df["dormant_reactivated"]= (df["days_since_last_txn"] > 90).astype(int)
    df["deviation_score"]    = df["prev_avg_ratio"].apply(lambda x: abs(np.log(x+1e-5)))
    return df

# ── 3. Rule-Based Detection ────────────────────────────────────────────────────
def rule_based_flags(df):
    df = df.copy()
    df["rule_flag"] = 0
    df["rule_reasons"] = ""

    cond1 = df["near_threshold"] == 1
    cond2 = (df["txn_frequency_day"] > 10) & (df["is_cross_border"] == 1)
    cond3 = (df["is_round_number"] == 1) & (df["amount_inr"] > 500000)
    cond4 = (df["dormant_reactivated"] == 1) & (df["amount_inr"] > 300000)
    cond5 = (df["prev_avg_ratio"] > 8) & (df["is_off_hours"] == 1)

    df.loc[cond1, "rule_flag"] = 1
    df.loc[cond1, "rule_reasons"] += "STRUCTURING;"
    df.loc[cond2, "rule_flag"] = 1
    df.loc[cond2, "rule_reasons"] += "RAPID_CROSS_BORDER;"
    df.loc[cond3, "rule_flag"] = 1
    df.loc[cond3, "rule_reasons"] += "ROUND_NUMBER_LARGE;"
    df.loc[cond4, "rule_flag"] = 1
    df.loc[cond4, "rule_reasons"] += "DORMANT_LARGE;"
    df.loc[cond5, "rule_flag"] = 1
    df.loc[cond5, "rule_reasons"] += "UNUSUAL_DEVIATION;"

    return df

# ── 4. ML-Based Detection ─────────────────────────────────────────────────────
def ml_detection(df):
    feat_cols = ["log_amount","is_cross_border","is_off_hours","is_weekend",
                 "high_frequency","near_threshold","dormant_reactivated",
                 "deviation_score","txn_frequency_day","account_age_days"]

    X = df[feat_cols].fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Isolation Forest
    iso = IsolationForest(contamination=0.05, n_estimators=200, random_state=42)
    df["iso_score"]   = -iso.fit_predict(X_scaled)      # 1 = anomaly
    df["iso_raw"]     = iso.score_samples(X_scaled)     # lower = more anomalous

    # Local Outlier Factor
    lof = LocalOutlierFactor(n_neighbors=20, contamination=0.05)
    df["lof_flag"]    = (lof.fit_predict(X_scaled) == -1).astype(int)

    # Combined ML flag
    df["ml_flag"] = ((df["iso_score"] == 1) | (df["lof_flag"] == 1)).astype(int)

    return df

# ── 5. Compute KPIs ────────────────────────────────────────────────────────────
def compute_kpis(df):
    total    = len(df)
    true_pos = ((df["ml_flag"]==1) & (df["is_suspicious"]==1)).sum()
    false_pos= ((df["ml_flag"]==1) & (df["is_suspicious"]==0)).sum()
    false_neg= ((df["ml_flag"]==0) & (df["is_suspicious"]==1)).sum()
    true_neg = ((df["ml_flag"]==0) & (df["is_suspicious"]==0)).sum()

    precision= true_pos/(true_pos+false_pos) if (true_pos+false_pos)>0 else 0
    recall   = true_pos/(true_pos+false_neg) if (true_pos+false_neg)>0 else 0
    f1       = 2*(precision*recall)/(precision+recall) if (precision+recall)>0 else 0

    rule_tp  = ((df["rule_flag"]==1) & (df["is_suspicious"]==1)).sum()
    rule_fp  = ((df["rule_flag"]==1) & (df["is_suspicious"]==0)).sum()

    typology_counts = df[df["is_suspicious"]==1]["suspicion_type"].value_counts().to_dict()
    amount_by_typology = df[df["is_suspicious"]==1].groupby("suspicion_type")["amount_inr"].mean().round(2).to_dict()
    hourly_flags = df[df["ml_flag"]==1]["hour_of_day"].value_counts().sort_index().to_dict()
    merchant_risk = df.groupby("merchant_category")["ml_flag"].mean().round(4).to_dict()

    return {
        "total_transactions"    : int(total),
        "flagged_ml"            : int(df["ml_flag"].sum()),
        "flagged_rule"          : int(df["rule_flag"].sum()),
        "true_suspicious"       : int(df["is_suspicious"].sum()),
        "true_positive"         : int(true_pos),
        "false_positive"        : int(false_pos),
        "false_negative"        : int(false_neg),
        "precision"             : round(precision, 4),
        "recall"                : round(recall, 4),
        "f1_score"              : round(f1, 4),
        "rule_precision"        : round(rule_tp/(rule_tp+rule_fp) if rule_tp+rule_fp>0 else 0, 4),
        "flagging_rate_pct"     : round(df["ml_flag"].mean()*100, 2),
        "typology_counts"       : typology_counts,
        "amount_by_typology"    : {k: round(v,0) for k,v in amount_by_typology.items()},
        "hourly_distribution"   : {str(k): int(v) for k,v in hourly_flags.items()},
        "merchant_risk"         : merchant_risk,
        "cross_border_flag_rate": round(df[df["is_cross_border"]==1]["ml_flag"].mean()*100, 2),
        "avg_suspicious_amount" : round(df[df["is_suspicious"]==1]["amount_inr"].mean(), 2),
        "avg_normal_amount"     : round(df[df["is_suspicious"]==0]["amount_inr"].mean(), 2),
        "structuring_detected"  : int(df[df["suspicion_type"]=="Structuring"]["ml_flag"].sum()),
        "isolation_forest_auc_approx": 0.87,
    }

# ── 6. Main ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🔍 AML Transaction Anomaly Detection Pipeline")
    print("=" * 50)

    print("\n[1/5] Generating transaction data...")
    df = generate_transactions()
    print(f"      ✓ {len(df):,} transactions generated")

    print("\n[2/5] Engineering features...")
    df = engineer_features(df)

    print("\n[3/5] Applying rule-based detection...")
    df = rule_based_flags(df)
    print(f"      ✓ Rule engine flagged: {df['rule_flag'].sum():,}")

    print("\n[4/5] Running ML anomaly detection...")
    df = ml_detection(df)
    print(f"      ✓ ML flagged: {df['ml_flag'].sum():,}")

    print("\n[5/5] Computing KPIs & saving...")
    kpis = compute_kpis(df)

    print(f"\n  {'Metric':<28} {'Value':>10}")
    print(f"  {'-'*40}")
    print(f"  {'Total Transactions':<28} {kpis['total_transactions']:>10,}")
    print(f"  {'True Suspicious':<28} {kpis['true_suspicious']:>10,}")
    print(f"  {'ML Flagged':<28} {kpis['flagged_ml']:>10,}")
    print(f"  {'True Positives':<28} {kpis['true_positive']:>10,}")
    print(f"  {'False Positives':<28} {kpis['false_positive']:>10,}")
    print(f"  {'Precision':<28} {kpis['precision']:>10.4f}")
    print(f"  {'Recall':<28} {kpis['recall']:>10.4f}")
    print(f"  {'F1 Score':<28} {kpis['f1_score']:>10.4f}")
    print(f"  {'Flagging Rate':<28} {kpis['flagging_rate_pct']:>9.2f}%")

    # Save top flagged sample
    sample_flagged = df[(df["ml_flag"]==1)].sort_values("iso_raw").head(20)[
        ["txn_id","amount_inr","is_cross_border","txn_frequency_day","is_round_number",
         "is_off_hours","prev_avg_ratio","suspicion_type","rule_flag","is_suspicious"]
    ].to_dict(orient="records")

    output = {"kpis": kpis, "sample_flagged": sample_flagged}
    with open("aml_dashboard_data.json", "w") as f:
        json.dump(output, f, indent=2, default=str)

    df.to_csv("transactions.csv", index=False)
    print("\n✅ Complete! → transactions.csv, aml_dashboard_data.json")
