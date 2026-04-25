"""
eval.py — LLM answer evaluation using cosine groundedness and BERTScore faithfulness.
Context is passed as a list of plain strings.
"""

from sklearn.metrics.pairwise import cosine_similarity
from langchain_community.embeddings import HuggingFaceEmbeddings
from bert_score import score as bert_score_fn

# Shared embedding model (loaded once)
_embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def cosine_groundedness(answer: str, context: list[str]) -> float:
    """
    Measure how grounded the answer is in the context via cosine similarity.

    Args:
        answer:  The LLM-generated answer.
        context: List of context strings retrieved for the question.

    Returns:
        Cosine similarity score between 0.0 and 1.0.
    """
    if not answer or not context:
        return 0.0

    try:
        context_string = "\n\n".join(context)
        answer_emb = _embedding_model.embed_query(answer)
        context_emb = _embedding_model.embed_query(context_string)
        return float(cosine_similarity([answer_emb], [context_emb])[0][0])
    except Exception as e:
        print(f"⚠️  cosine_groundedness error: {e}")
        return 0.0


def bertscore_faithfulness(answer: str, context: list[str]) -> float:
    """
    Measure semantic faithfulness of the answer to the context using BERTScore F1.

    Args:
        answer:  The LLM-generated answer.
        context: List of context strings retrieved for the question.

    Returns:
        BERTScore F1 between 0.0 and 1.0.
    """
    if not answer or not context:
        return 0.0

    try:
        context_string = "\n\n".join(context)
        _, _, F1 = bert_score_fn([answer], [context_string], lang="en", verbose=False)
        return float(F1[0])
    except Exception as e:
        print(f"⚠️  bertscore_faithfulness error: {e}")
        return 0.0
