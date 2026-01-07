def retrieve(query, embedder, index, chunks, k=4):
    """
    Retrieve top-k most relevant chunks for a query.
    """

    query_embedding = embedder.encode([query])
    scores, indices = index.search(query_embedding, k)

    results = []
    for idx in indices[0]:
        results.append(chunks[idx])

    return results