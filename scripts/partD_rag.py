import json
import os
import sys
sys.path.insert(0, ".")

import joblib
import numpy as np
import pandas as pd
from src.rag import BM25Retriever, PolicyRAG

os.makedirs("experiments", exist_ok=True)

with open("data/help_center.json", "r", encoding="utf-8") as f:
    docs = json.load(f)
with open("data/golden_set.json", "r", encoding="utf-8") as f:
    golden = json.load(f)

retrievers = {
    "Word TF-IDF (1-2 gram)": PolicyRAG(mode="word_tfidf"),
    "Hybrid Word+Char TF-IDF": PolicyRAG(mode="hybrid_tfidf"),
    "Hybrid + Domain Synonyms": PolicyRAG(mode="hybrid_synonyms"),
    "BM25 (Okapi)": BM25Retriever(docs),
}

bench_rows = []
missed = []

for name, ret in retrievers.items():
    r1, r3, rr = [], [], []
    for item in golden:
        q = item["question"]
        expected = item["expected_doc_id"]
        hits = ret.retrieve(q, top_k=3)
        hit_ids = [h["doc_id"] for h in hits]

        r1.append(1.0 if hit_ids[0] == expected else 0.0)
        r3.append(1.0 if expected in hit_ids else 0.0)
        rr.append(1.0 / (hit_ids.index(expected) + 1) if expected in hit_ids else 0.0)

        if name == "Hybrid + Domain Synonyms" and hit_ids[0] != expected:
            missed.append({"question": q, "expected": expected, "got": hit_ids[0], "top3": hit_ids})

    bench_rows.append({
        "retriever": name,
        "recall_at_1": round(float(np.mean(r1)), 4),
        "recall_at_3": round(float(np.mean(r3)), 4),
        "mrr_at_3": round(float(np.mean(rr)), 4),
    })

bench_df = pd.DataFrame(bench_rows)
bench_df.to_csv("experiments/rag_benchmark.csv", index=False)
print("Golden-set retrieval benchmark (16 questions):")
print(bench_df.to_string(index=False))

if missed:
    print("\nRemaining rank-1 misses (Hybrid + Domain Synonyms):")
    for m in missed:
        print(f"  Q: {m['question']} | expected={m['expected']} | got={m['got']}")

rag = retrievers["Hybrid + Domain Synonyms"]
clf = joblib.load("models/ticket_classifier.joblib")

demo_queries = [
    "My food came 40 minutes later than promised, do I get anything?",
    "What does ZPOL-GC-04 say?",
    "How can I buy Zomato shares or get a free iPhone?",
]

print("\nEnd-to-end grounded support assistant checks:")
for q in demo_queries:
    probs = clf.predict_proba([q])[0]
    max_p = float(probs.max())
    cat = clf.classes_[int(probs.argmax())] if max_p >= 0.35 else "out_of_scope / general"
    resp = rag.answer(q)
    print(f"\nQuery: {q}")
    print(f"  Ticket route: {cat} (conf={max_p:.2f})")
    print(f"  Grounded: {resp['grounded']} (hybrid={resp['top_score']}, word={resp['word_score']}) | Citations: {resp['citations']}")
    print(f"  Reply: {resp['answer']}")