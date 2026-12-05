import json
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion

SYNONYMS = {
    "compensated": "refund refunds",
    "reimbursement": "refund refunds",
    "money": "refund refunded",
    "erased": "deletion delete account",
    "erase": "deletion delete account",
    "personal": "account",
    "partner": "rider",
    "picking": "reached",
    "calls": "reached",
    "spoiled": "food quality complaints",
    "stale": "food quality complaints",
    "coupon": "promo",
    "coupons": "promo",
    "mobile": "phone",
    "cash": "cod cash",
    "received": "missing",
}


def _tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def expand_query(query):
    tokens = _tokenize(query)
    extra = [SYNONYMS[t] for t in tokens if t in SYNONYMS]
    return f"{query} {' '.join(extra)}".strip()


class BM25Retriever:
    """Lightweight Okapi BM25 retriever over help-center documents."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.corpus_tokens = [_tokenize(f"{d['doc_id']} {d['text']}") for d in docs]
        self.N = len(self.corpus_tokens)
        self.doc_lens = np.array([len(t) for t in self.corpus_tokens], dtype=float)
        self.avgdl = float(self.doc_lens.mean()) if self.N else 1.0

        df = {}
        for tokens in self.corpus_tokens:
            for w in set(tokens):
                df[w] = df.get(w, 0) + 1
        self.idf = {
            w: float(np.log((self.N - freq + 0.5) / (freq + 0.5) + 1.0))
            for w, freq in df.items()
        }

    def scores(self, query):
        q_tokens = _tokenize(query)
        out = np.zeros(self.N, dtype=float)
        for i, d_tokens in enumerate(self.corpus_tokens):
            tf = {}
            for w in d_tokens:
                tf[w] = tf.get(w, 0) + 1
            dl = self.doc_lens[i]
            score = 0.0
            for w in q_tokens:
                if w not in tf:
                    continue
                f = tf[w]
                idf = self.idf.get(w, 0.0)
                score += idf * (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out[i] = score
        return out

    def retrieve(self, query, top_k=3):
        s = self.scores(query)
        idx = np.argsort(s)[::-1][:top_k]
        return [
            {"doc_id": self.docs[i]["doc_id"], "text": self.docs[i]["text"], "score": float(s[i])}
            for i in idx
        ]


class PolicyRAG:
    """Grounded policy retriever + refusal guardrail for support Q&A."""

    def __init__(self, help_center_path="data/help_center.json", mode="hybrid_synonyms"):
        with open(help_center_path, "r", encoding="utf-8") as f:
            self.docs = json.load(f)

        corpus = [f"{d['doc_id']} {d['text']}" for d in self.docs]
        self.mode = mode

        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.word_matrix = self.word_vec.fit_transform(corpus)

        if mode == "word_tfidf":
            self.vectorizer = self.word_vec
            self.doc_matrix = self.word_matrix
        else:
            self.vectorizer = FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
            ])
            self.doc_matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(self, query, top_k=3):
        q_text = expand_query(query) if self.mode == "hybrid_synonyms" else query
        q_vec = self.vectorizer.transform([q_text])
        sims = cosine_similarity(q_vec, self.doc_matrix).ravel()
        word_sims = cosine_similarity(self.word_vec.transform([q_text]), self.word_matrix).ravel()
        idx = np.argsort(sims)[::-1][:top_k]
        return [
            {
                "doc_id": self.docs[i]["doc_id"],
                "text": self.docs[i]["text"],
                "score": round(float(sims[i]), 4),
                "word_score": round(float(word_sims[i]), 4),
            }
            for i in idx
        ]

    def answer(self, query, top_k=2, min_score=0.22, min_word_score=0.12):
        hits = self.retrieve(query, top_k=top_k)
        if not hits or hits[0]["score"] < min_score or hits[0]["word_score"] < min_word_score:
            return {
                "grounded": False,
                "top_score": hits[0]["score"] if hits else 0.0,
                "word_score": hits[0]["word_score"] if hits else 0.0,
                "citations": [],
                "answer": "I do not have a verified policy covering this request. Please escalate to a human support agent.",
            }
        top = hits[0]
        return {
            "grounded": True,
            "top_score": top["score"],
            "word_score": top["word_score"],
            "citations": [top["doc_id"]],
            "answer": f"According to [{top['doc_id']}]: {top['text']}",
        }