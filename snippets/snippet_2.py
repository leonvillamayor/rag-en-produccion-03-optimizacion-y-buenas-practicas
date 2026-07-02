from sentence_transformers import CrossEncoder
reranker = CrossEncoder("BAAI/bge-reranker-base")

pairs = [(query, chunk) for chunk in candidate_chunks]
scores = reranker.predict(pairs)
top_chunks = [chunk for _, chunk in sorted(zip(scores, candidate_chunks), reverse=True)][:5]