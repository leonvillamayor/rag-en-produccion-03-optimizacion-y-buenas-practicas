from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_recall

result = evaluate(
    dataset=eval_dataset,
    metrics=[faithfulness, answer_relevancy, context_recall],
    llm=judge_llm,
    embeddings=embeddings,
)
print(result.to_pandas().mean(numeric_only=True))