"""
Evaluation Module - KPI Metrics Calculation
Calculates MRR, Top-k Accuracy, Recall, Accuracy, Faithfulness
"""
import json
import numpy as np
from typing import List, Dict, Any, Tuple
from pathlib import Path
from datetime import datetime


class RetrievalEvaluator:
    """Evaluate retrieval metrics: MRR, Top-k Accuracy, Recall"""

    def __init__(self, ground_truth_path: str = None):
        self.ground_truth = {}  # query_id -> relevant_chunk_ids
        if ground_truth_path:
            self.load_ground_truth(ground_truth_path)

    def load_ground_truth(self, path: str):
        """Load ground truth relevance judgments"""
        with open(path, 'r') as f:
            self.ground_truth = json.load(f)

    def calculate_mrr(self, queries: List[str], retrieved_results: List[List[str]],
                      relevant_chunks: List[List[str]]) -> float:
        """
        Calculate Mean Reciprocal Rank

        Args:
            queries: List of queries
            retrieved_results: List of retrieved chunk_ids per query
            relevant_chunks: List of relevant chunk_ids per query

        Returns:
            MRR score (0-1)
        """
        reciprocal_ranks = []

        for i, (query_results, query_relevant) in enumerate(zip(retrieved_results, relevant_chunks)):
            # Find rank of first relevant chunk
            rank = None
            for j, chunk_id in enumerate(query_results, 1):
                if chunk_id in query_relevant:
                    rank = j
                    break

            if rank:
                reciprocal_ranks.append(1.0 / rank)
            else:
                reciprocal_ranks.append(0.0)

        return np.mean(reciprocal_ranks) if reciprocal_ranks else 0.0

    def calculate_top_k_accuracy(self, retrieved_results: List[List[str]],
                                  relevant_chunks: List[List[str]], k: int = 5) -> float:
        """
        Calculate Top-k Accuracy

        Args:
            retrieved_results: List of retrieved chunk_ids
            relevant_chunks: List of relevant chunk_ids
            k: Number of top results to consider

        Returns:
            Top-k accuracy (0-1)
        """
        hits = 0

        for results, relevant in zip(retrieved_results, relevant_chunks):
            top_k = results[:k]
            if any(chunk_id in relevant for chunk_id in top_k):
                hits += 1

        return hits / len(retrieved_results) if retrieved_results else 0.0

    def calculate_recall(self, retrieved_results: List[List[str]],
                         relevant_chunks: List[List[str]], k: int = 5) -> float:
        """
        Calculate Recall@k

        Args:
            retrieved_results: List of retrieved chunk_ids
            relevant_chunks: List of relevant chunk_ids
            k: Number of results to consider

        Returns:
            Recall@k (0-1)
        """
        recalls = []

        for results, relevant in zip(retrieved_results, relevant_chunks):
            top_k = results[:k]
            retrieved_relevant = sum(1 for chunk_id in top_k if chunk_id in relevant)

            if len(relevant) > 0:
                recalls.append(retrieved_relevant / len(relevant))
            else:
                recalls.append(0.0)

        return np.mean(recalls) if recalls else 0.0


class GenerationEvaluator:
    """Evaluate generation metrics: Accuracy, Faithfulness"""

    def __init__(self):
        pass

    def calculate_accuracy(self, predictions: List[str], ground_truth: List[str],
                           is_mcq: bool = False) -> float:
        """
        Calculate Accuracy

        Args:
            predictions: List of predicted answers
            ground_truth: List of correct answers
            is_mcq: Whether this is multiple choice

        Returns:
            Accuracy (0-1)
        """
        if is_mcq:
            # For MCQ, check exact match of option letter
            matches = sum(1 for pred, truth in zip(predictions, ground_truth)
                         if pred.strip().upper() == truth.strip().upper())
        else:
            # For free text, use fuzzy matching (simplified: exact match for MVP)
            matches = sum(1 for pred, truth in zip(predictions, ground_truth)
                         if pred.strip().lower() == truth.strip().lower())

        return matches / len(predictions) if predictions else 0.0

    def calculate_faithfulness(self, responses: List[Dict[str, Any]]) -> float:
        """
        Calculate Faithfulness score

        Checks if claims in responses are supported by cited evidence.
        Simplified version: checks if citations are present and response
        doesn't claim certainty without evidence.

        Args:
            responses: List of response dicts with citations and answers

        Returns:
            Faithfulness score (0-1)
        """
        faithfulness_scores = []

        for response in responses:
            score = 1.0  # Start with perfect score

            answer = response.get("answer", "")
            citations = response.get("citations", [])
            insufficient = response.get("insufficient_evidence", False)

            # Check 1: Citations present for substantive answers
            if not insufficient and len(citations) == 0:
                score -= 0.3

            # Check 2: "Insufficient evidence" properly flagged
            if insufficient:
                # If flagged, check if it's appropriate (no citations)
                if len(citations) > 0:
                    score -= 0.2  # Inconsistent

            # Check 3: Answer length vs citations ratio
            if len(answer) > 100 and len(citations) < 2:
                score -= 0.1  # Long answer with few citations

            # Check 4: Confidence alignment
            confidence = response.get("confidence", 0.5)
            if confidence > 0.9 and len(citations) < 2:
                score -= 0.2  # High confidence without evidence

            faithfulness_scores.append(max(0.0, score))

        return np.mean(faithfulness_scores) if faithfulness_scores else 0.0


class KPIMetricTracker:
    """Track and report all KPI metrics"""

    def __init__(self, report_dir: str = "reports"):
        self.report_dir = Path(report_dir)
        self.report_dir.mkdir(parents=True, exist_ok=True)

        self.targets = {
            "MRR": 0.75,
            "TOP_K_ACCURACY": 0.85,
            "RECALL": 0.85,
            "ACCURACY": 0.80,
            "FAITHFULNESS": 0.90
        }

        self.metrics = {}
        self.evaluation_history = []

    def record_evaluation(self, retrieval_metrics: Dict[str, float],
                          generation_metrics: Dict[str, float],
                          latency_metrics: Dict[str, float] = None) -> Dict[str, Any]:
        """Record a complete evaluation run"""

        run_metrics = {
            "timestamp": datetime.now().isoformat(),
            "MRR": retrieval_metrics.get("MRR", 0.0),
            "TOP_K_ACCURACY": retrieval_metrics.get("TOP_K_ACCURACY", 0.0),
            "RECALL": retrieval_metrics.get("RECALL", 0.0),
            "ACCURACY": generation_metrics.get("ACCURACY", 0.0),
            "FAITHFULNESS": generation_metrics.get("FAITHFULNESS", 0.0)
        }

        if latency_metrics:
            run_metrics["AVG_LATENCY"] = latency_metrics.get("avg", 0.0)
            run_metrics["P95_LATENCY"] = latency_metrics.get("p95", 0.0)

        self.metrics = run_metrics
        self.evaluation_history.append(run_metrics)

        # Check pass/fail
        run_metrics["PASS_COUNT"] = sum(
            1 for key, target in self.targets.items()
            if key in run_metrics and run_metrics[key] >= target
        )
        run_metrics["TOTAL_METRICS"] = len(self.targets)

        return run_metrics

    def get_scorecard(self) -> Dict[str, Any]:
        """Get current scorecard with pass/fail status"""
        if not self.metrics:
            return {"error": "No evaluation recorded yet"}

        scorecard = {
            "metrics": {},
            "pass_count": 0,
            "total": len(self.targets),
            "timestamp": self.metrics.get("timestamp", "")
        }

        for metric, target in self.targets.items():
            actual = self.metrics.get(metric, 0.0)
            passed = actual >= target

            scorecard["metrics"][metric] = {
                "target": target,
                "actual": actual,
                "passed": passed,
                "status": "PASS" if passed else "NEEDS IMPROVEMENT"
            }

            if passed:
                scorecard["pass_count"] += 1

        return scorecard

    def save_scorecard(self, filename: str = "scorecard.json"):
        """Save scorecard to file"""
        scorecard = self.get_scorecard()

        output_path = self.report_dir / filename
        with open(output_path, 'w') as f:
            json.dump(scorecard, f, indent=2, default=str)

        print(f"Scorecard saved to {output_path}")
        return str(output_path)

    def print_scorecard(self):
        """Print formatted scorecard"""
        scorecard = self.get_scorecard()

        print("\n" + "=" * 50)
        print("       TELECOM RAG - KPI SCORECARD")
        print("=" * 50)
        print(f"Timestamp: {scorecard.get('timestamp', 'N/A')}")
        print("-" * 50)
        print(f"{'Metric':<20} {'Target':<10} {'Actual':<10} {'Status':<15}")
        print("-" * 50)

        for metric, data in scorecard["metrics"].items():
            status_icon = "✓ PASS" if data["passed"] else "✗ NEEDS IMPROVEMENT"
            print(f"{metric:<20} {data['target']:<10.2f} {data['actual']:<10.2f} {status_icon:<15}")

        print("-" * 50)
        print(f"Overall: {scorecard['pass_count']}/{scorecard['total']} metrics passing")
        print("=" * 50)


def run_evaluation(retriever, generator, test_queries: List[str],
                   relevant_chunks: List[List[str]],
                   ground_truth_answers: List[str] = None) -> Dict[str, Any]:
    """
    Run complete evaluation on test set

    Args:
        retriever: HybridRetriever instance
        generator: GroundedGenerator instance
        test_queries: List of test queries
        relevant_chunks: List of relevant chunk_ids per query
        ground_truth_answers: List of correct answers (for accuracy)

    Returns:
        Complete metrics dictionary
    """
    retrieval_eval = RetrievalEvaluator()
    generation_eval = GenerationEvaluator()

    retrieved_results = []
    generated_answers = []
    responses = []

    print(f"Running evaluation on {len(test_queries)} queries...")

    for i, query in enumerate(test_queries):
        # Retrieve
        results = retriever.retrieve(query, top_k=5)
        chunk_ids = [r["chunk_id"] for r in results]
        retrieved_results.append(chunk_ids)

        # Generate
        response = generator.generate_qa_response(query, results)
        generated_answers.append(response.get("answer", ""))
        responses.append(response)

        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1}/{len(test_queries)} queries")

    # Calculate metrics
    metrics = {}

    # Retrieval metrics
    metrics["MRR"] = retrieval_eval.calculate_mrr(test_queries, retrieved_results, relevant_chunks)
    metrics["TOP_K_ACCURACY"] = retrieval_eval.calculate_top_k_accuracy(retrieved_results, relevant_chunks, k=5)
    metrics["RECALL"] = retrieval_eval.calculate_recall(retrieved_results, relevant_chunks, k=5)

    # Generation metrics
    if ground_truth_answers:
        metrics["ACCURACY"] = generation_eval.calculate_accuracy(generated_answers, ground_truth_answers, is_mcq=True)
    else:
        # Estimate accuracy from response confidence
        metrics["ACCURACY"] = np.mean([r.get("confidence", 0.5) for r in responses])

    metrics["FAITHFULNESS"] = generation_eval.calculate_faithfulness(responses)

    print("\nEvaluation Results:")
    print(f"  MRR: {metrics['MRR']:.3f}")
    print(f"  Top-5 Accuracy: {metrics['TOP_K_ACCURACY']:.3f}")
    print(f"  Recall@5: {metrics['RECALL']:.3f}")
    print(f"  Accuracy: {metrics['ACCURACY']:.3f}")
    print(f"  Faithfulness: {metrics['FAITHFULNESS']:.3f}")

    return metrics


if __name__ == "__main__":
    # Demo usage
    tracker = KPIMetricTracker()

    # Simulate metrics
    tracker.record_evaluation(
        retrieval_metrics={"MRR": 0.82, "TOP_K_ACCURACY": 0.89, "RECALL": 0.87},
        generation_metrics={"ACCURACY": 0.83, "FAITHFULNESS": 0.92},
        latency_metrics={"avg": 2.4, "p95": 5.1}
    )

    tracker.print_scorecard()
    tracker.save_scorecard()
