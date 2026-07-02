from langchain.retrievers import MMRRetriever

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 5, "lambda_mult": 0.5}  # 0= diversificar, 1= relevancia pura
)