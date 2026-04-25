# LLM Evaluation & Monitoring System

A lightweight Python module for evaluating LLM-generated answers against retrieved context. Measures answer groundedness and semantic faithfulness using embedding-based and token-level metrics.

---

## Features

- **Cosine Groundedness** — embeds the answer and context with `all-MiniLM-L6-v2` and computes cosine similarity to measure how well the answer is grounded in the source material
- **BERTScore Faithfulness** — computes BERTScore F1 between the answer and context for deep semantic faithfulness evaluation

---

## Setup

```bash
pip install -r requirements.txt
```

## Run the demo

```bash
python test.py
```

Expected output:

```
==================================================
📊 LLM EVALUATION RESULTS
==================================================
  Question : What is transfer learning in deep learning?
  Answer   : Transfer learning allows a model pre-trained on a large dataset...
--------------------------------------------------
  📐 Cosine Groundedness : 0.8901
  🎯 BERTScore F1        : 0.9213
  ⭐ Overall Score       : 0.9057
==================================================
```

---

## Usage in your own code

```python
from eval import cosine_groundedness, bertscore_faithfulness

context = [
    "Chunk one from your retriever...",
    "Chunk two from your retriever...",
]
answer = "The LLM-generated answer."

cosine_score = cosine_groundedness(answer, context)
bert_score   = bertscore_faithfulness(answer, context)
overall      = cosine_score * 0.5 + bert_score * 0.5
```

Both functions accept:
- `answer` — a plain string
- `context` — a list of plain strings (e.g. retrieved chunks)

Both return a `float` between `0.0` and `1.0`. Empty inputs return `0.0` safely.

---

## Use Cases

- **RAG evaluation** — score how well a RAG pipeline's answers are grounded in retrieved documents
- **Hallucination detection** — low cosine or BERTScore signals the answer drifted from the source
- **Parameter tuning** — use scores as a fitness signal (e.g. in a genetic algorithm optimizer)

---

## Project Structure

```
llm-eval-monitor/
├── eval.py          # cosine_groundedness and bertscore_faithfulness functions
├── test.py          # Runnable demo with sample data
├── requirements.txt
└── README.md
```

---

## License

MIT
