from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import numpy as np

# Score denso
embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
query_emb = embedder.encode(query, normalize_embeddings=True)
doc_embs = embedder.encode(docs, normalize_embeddings=True)
dense_scores = doc_embs @ query_emb

# Score léxico
tokenized_corpus = [d.lower().split() for d in docs]
bm25 = BM25Okapi(tokenized_corpus)
bm25_scores = np.array(bm25.get_scores(query.lower().split()))

# Fusión (RRF - Reciprocal Rank Fusion)
def rrf(rank_dense, rank_bm25, k=60):
    return 1/(k + rank_dense) + 1/(k + rank_bm25)

# Normalizar ranks y combinar
final_scores = rrf(dense_ranks, bm25_ranks)