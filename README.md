# Paper_BOT
Final Year Project

## RAG evaluation

The evaluation endpoint uses RAGAS and Gemini. Install the evaluation dependencies
in the same Python environment as the backend:

```powershell
python -m pip install ragas google-genai
```

Set `GEMINI_API_KEY` in the backend environment, upload and process papers, then
send reference question/answer pairs to `POST /v1/evaluate`:

```json
{
  "examples": [
    {
      "question": "What is the paper's main finding?",
      "ground_truth": "The reference answer based on the paper."
    }
  ]
}
```

The response contains aggregate scores and per-example answers, retrieved
contexts, and scores for faithfulness, answer relevancy, context precision, and
context recall. RAGAS uses Gemini for evaluation and Gemini embeddings for answer
relevancy.
