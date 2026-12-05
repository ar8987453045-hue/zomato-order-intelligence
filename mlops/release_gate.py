import json
import sys
import pandas as pd

def run_gates():
    with open("models/eta_model_meta.json") as f:
        eta = json.load(f)
    with open("models/cancel_model_meta.json") as f:
        cancel = json.load(f)
    rag_df = pd.read_csv("experiments/rag_benchmark.csv")
    best_rag = rag_df[rag_df["retriever"] == "Hybrid + Domain Synonyms"].iloc[0]

    gates = [
        ("ETA RMSE <= 10.325 min", eta["final_test_rmse_min"] <= 10.325, eta["final_test_rmse_min"]),
        ("ETA reduction >= 30%", eta["reduction_pct"] >= 30.0, eta["reduction_pct"]),
        ("Cancel ROC-AUC >= 0.75", cancel["test_roc_auc"] >= 0.75, cancel["test_roc_auc"]),
        ("Cancel PR-AUC >= 0.25", cancel["test_pr_auc"] >= 0.25, cancel["test_pr_auc"]),
        ("RAG Recall@1 >= 0.80", float(best_rag["recall_at_1"]) >= 0.80, float(best_rag["recall_at_1"])),
    ]

    all_ok = True
    print("MLOps Release Gate Check:")
    for name, ok, val in gates:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name} (actual={val})")
        if not ok:
            all_ok = False

    if not all_ok:
        sys.exit(1)
    print("All release gates PASSED.")


if __name__ == "__main__":
    run_gates()