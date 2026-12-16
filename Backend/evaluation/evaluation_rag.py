from __future__ import annotations

import logging
import math
import os
from statistics import mean
from typing import Any, Sequence

from dotenv import load_dotenv

from Backend.Schema.schema import EvaluationExample
from Backend.Service.query_service import Query_engine
from Backend.config.configuration import LLM_MODEL


logger = logging.getLogger(__name__)

METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)


class RAGEvaluationService:
    """Evaluate the existing RAG query pipeline with RAGAS metrics."""

    async def evaluate(self, examples: Sequence[EvaluationExample]) -> dict[str, Any]:
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is missing; configure it before running RAGAS evaluation.")

        try:
            from google import genai
            from ragas.embeddings import GoogleEmbeddings
            from ragas.llms import llm_factory
            from ragas.metrics.collections import (
                AnswerRelevancy,
                ContextPrecision,
                ContextRecall,
                Faithfulness,
            )
        except ImportError as exc:
            raise RuntimeError(
                "RAGAS evaluation dependencies are missing. Install them with "
                "`python -m pip install ragas google-genai`."
            ) from exc

        client = genai.Client(api_key=api_key)
        evaluator_llm = llm_factory(LLM_MODEL, provider="google", client=client)
        evaluator_embeddings = GoogleEmbeddings(client=client, model="gemini-embedding-001")
        faithfulness = Faithfulness(llm=evaluator_llm)
        answer_relevancy = AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings)
        context_precision = ContextPrecision(llm=evaluator_llm)
        context_recall = ContextRecall(llm=evaluator_llm)
        query_engine = Query_engine()

        results: list[dict[str, Any]] = []
        for example in examples:
            query_result = query_engine.query(example.question)
            if query_result:
                answer, retrieved_chunks = query_result
            else:
                answer, retrieved_chunks = "No relevant information found.", []

            contexts = [chunk["text"] for chunk in retrieved_chunks]
            faithfulness_score = await faithfulness.ascore(
                user_input=example.question,
                response=answer,
                retrieved_contexts=contexts,
            )
            relevancy_score = await answer_relevancy.ascore(
                user_input=example.question,
                response=answer,
            )
            precision_score = await context_precision.ascore(
                user_input=example.question,
                reference=example.ground_truth,
                retrieved_contexts=contexts,
            )
            recall_score = await context_recall.ascore(
                user_input=example.question,
                reference=example.ground_truth,
                retrieved_contexts=contexts,
            )

            scores = {
                "faithfulness": self._score_value(faithfulness_score.value),
                "answer_relevancy": self._score_value(relevancy_score.value),
                "context_precision": self._score_value(precision_score.value),
                "context_recall": self._score_value(recall_score.value),
            }
            results.append(
                {
                    "question": example.question,
                    "ground_truth": example.ground_truth,
                    "answer": answer,
                    "retrieved_contexts": contexts,
                    "scores": scores,
                }
            )

        aggregate_scores = {
            metric_name: self._average_score(results, metric_name)
            for metric_name in METRIC_NAMES
        }
        logger.info("Completed RAGAS evaluation for %d examples.", len(results))
        return {
            "status": "Evaluation completed",
            "total_examples": len(results),
            "metrics": aggregate_scores,
            "results": results,
        }

    @staticmethod
    def _score_value(value: Any) -> float | None:
        if value is None:
            return None
        score = float(value)
        return score if math.isfinite(score) else None

    @staticmethod
    def _average_score(results: Sequence[dict[str, Any]], metric_name: str) -> float | None:
        scores = [
            result["scores"][metric_name]
            for result in results
            if result["scores"][metric_name] is not None
        ]
        return mean(scores) if scores else None
