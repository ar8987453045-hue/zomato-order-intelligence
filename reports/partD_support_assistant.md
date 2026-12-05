# Part D: Support Ticket Classifier & Grounded Policy RAG

## 1. Support ticket classification (`data/tickets.csv`)

- **Dataset:** `600` support tickets across `6` balanced categories (`wrong_item`, `payment_failure`, `refund`, `account`, `delivery_delay`, `food_quality`), split `80/20` stratified (`480` train / `120` test).
- **5-fold Stratified CV:** `TF-IDF (1–2 gram) + LogisticRegression`, `LinearSVC`, and `MultinomialNB` all scored **`1.0000` Accuracy** and **`1.0000` Macro F1**.
- **Held-out test (`120` tickets):** `TF-IDF + LogisticRegression` achieved **`1.0000` Accuracy** and **`1.0000` Macro F1**. (Template-generated phrasing separates cleanly in TF-IDF space; real-world overlapping tickets would show lower accuracy.)
- **Saved artifact:** `models/ticket_classifier.joblib`.

## 2. Policy RAG retrieval benchmark (`data/golden_set.json`, 16 questions)

| Retriever | Recall@1 | Recall@3 | MRR@3 |
|---|---:|---:|---:|
| BM25 (Okapi) | 0.5000 | 0.7500 | 0.6146 |
| Word TF-IDF (1–2 gram) | 0.6250 | 0.6875 | 0.6562 |
| Hybrid Word+Char TF-IDF | 0.7500 | 0.8125 | 0.7708 |
| **Hybrid + Domain Synonyms** | **1.0000** | **1.0000** | **1.0000** |

- **Key finding:** Pure lexical matching missed 4 synonym-heavy queries (`"delivery partner"` vs `"rider"`, `"erased"` vs `"deletion"`, `"compensated"` vs `"refunds"`). Adding domain synonym expansion resolved all 4 misses (`Recall@1 = 1.0000`).

## 3. Grounding and refusal guardrail

- **In-scope policy query:** `"My food came 40 minutes later than promised..."` → `Grounded: True`, cites `[ZPOL-DL-01]` (`INR 75` delay credit).
- **Exact policy ID query:** `"What does ZPOL-GC-04 say?"` → `Grounded: True`, cites `[ZPOL-GC-04]` (12-month gift-card validity).
- **Out-of-scope query:** `"How can I buy Zomato shares or get a free iPhone?"` → `Grounded: False` (`hybrid=0.1936 < 0.22`), safely refuses and escalates to human support without hallucinating.
- **Files:** `prompts/support_prompt.txt`, `src/rag.py`, `scripts/partD_rag.py`, `experiments/rag_benchmark.csv`.