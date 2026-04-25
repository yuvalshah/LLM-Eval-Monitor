"""
test.py — Demo: evaluate a sample LLM answer against retrieved context.
Run with: python test.py
"""

from eval import cosine_groundedness, bertscore_faithfulness

# Sample data
question = "What is transfer learning in deep learning?"

context = [
    "Transfer learning is a machine learning technique where a model trained on one task "
    "is reused as the starting point for a model on a different but related task.",
    "In deep learning, pre-trained models like BERT or ResNet are fine-tuned on specific "
    "downstream tasks, significantly reducing training time and data requirements.",
]

answer = (
    "Transfer learning allows a model pre-trained on a large dataset to be fine-tuned "
    "for a specific task, saving time and improving performance with less data."
)

# Run evaluation
cosine_score = cosine_groundedness(answer, context)
bert_score   = bertscore_faithfulness(answer, context)
overall      = cosine_score * 0.5 + bert_score * 0.5

# Print results
print("\n" + "=" * 50)
print("📊 LLM EVALUATION RESULTS")
print("=" * 50)
print(f"  Question : {question}")
print(f"  Answer   : {answer[:80]}...")
print("-" * 50)
print(f"  📐 Cosine Groundedness : {cosine_score:.4f}")
print(f"  🎯 BERTScore F1        : {bert_score:.4f}")
print(f"  ⭐ Overall Score       : {overall:.4f}")
print("=" * 50)
