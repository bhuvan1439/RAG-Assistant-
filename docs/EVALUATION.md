# Evaluation Methodology

This document describes the evaluation approach for measuring the Telecom RAG Assistant's performance against target KPIs.

## KPI Definitions

### 1. Mean Reciprocal Rank (MRR) - Target >75%

**What it measures:** How high the first relevant chunk appears in retrieval results.

**Formula:**
```
MRR = (1/n) * Σ(1/rank_i)
```
Where `rank_i` is the position of the first relevant chunk for query i.

**Example:**
- Query 1: Relevant chunk at position 1 → Score = 1.0
- Query 2: Relevant chunk at position 3 → Score = 0.33
- Query 3: Relevant chunk at position 2 → Score = 0.5
- MRR = (1.0 + 0.33 + 0.5) / 3 = 0.61

### 2. Top-k Accuracy - Target >85%

**What it measures:** Percentage of queries where at least one relevant chunk appears in top-k results (k=5).

**Formula:**
```
Top-k Acc = (hits / total_queries) * 100
```
Where `hits` = queries with relevant chunk in top-5.

### 3. Recall@k - Target >85%

**What it measures:** Of all relevant chunks for a query, what fraction was retrieved in top-k.

**Formula:**
```
Recall@k = (relevant_retrieved / total_relevant) * 100
```

### 4. Accuracy - Target >80%

**What it measures:** Percentage of correct final answers.

**For TeleQnA (MCQ):**
- Exact match with correct option (A/B/C/D)

**For Free-text:**
- LLM-judge with rubric-based scoring

### 5. Faithfulness - Target >90%

**What it measures:** Percentage of responses where all key claims are supported by retrieved evidence.

**Evaluation Method:**
1. **Citation Presence Check:** Response must include citations
2. **Claim Support Check:** Each claim must map to retrieved snippet
3. **Confidence Alignment:** High confidence requires strong evidence

**Scoring:**
- Start with 1.0
- -0.3 if no citations for substantive answer
- -0.2 if "insufficient evidence" flagged but citations present
- -0.1 if long answer (>100 chars) with <2 citations
- -0.2 if confidence >0.9 with <2 citations

## Evaluation Dataset

### TeleQnA Benchmark
- **Size:** 100-300 questions (subset of full 1,827)
- **Format:** Multiple choice (A/B/C/D)
- **Topics:** 3GPP specs (RRC, MAC, PHY, NAS)

### Retrieval Relevance Set
- **Size:** 50 queries with manually marked relevant chunks
- **Purpose:** MRR, Top-k, Recall calculation

### Generation Quality Set
- **Size:** 50 generated responses
- **Purpose:** Faithfulness evaluation

## Evaluation Protocol

### Fixed Parameters
- Same model version (Llama-3.1-70B)
- Same embedding model (BGE-small-en-v1.5)
- Same top-k (5) for all runs
- Same temperature (0.1)

### Reproducibility
- Fixed random seed (42)
- Timestamp logged with each run
- Git commit hash recorded

### Run Frequency
- Baseline: After initial build
- Regression: Before each major change
- Final: Frozen test set before submission

## Tuning Guidelines

### If MRR < 75%:
1. Adjust BM25/dense fusion weights (try 0.3/0.7, 0.5/0.5)
2. Add reranker (cross-encoder)
3. Improve chunk metadata (add topic tags)
4. Tune query preprocessing (preserve spec numbers)

### If Top-k Accuracy < 85%:
1. Increase retrieval candidates (N_lex, N_dense)
2. Improve chunk quality (better boundaries)
3. Add more domain-specific chunks
4. Tune fusion weights

### If Recall < 85%:
1. Increase top-k for retrieval
2. Use route-aware filtering
3. Expand chunk coverage
4. Add synonym expansion

### If Accuracy < 80%:
1. Increase top_k from 5 to 7
2. Tighten prompt grounding instructions
3. Lower temperature (0.05)
4. Add more relevant context chunks

### If Faithfulness < 90%:
1. Enforce citation requirement in prompt
2. Add post-generation grounding check
3. Lower temperature
4. Regenerate in strict mode if check fails

## Automated Evaluation Script

```bash
# Run full evaluation
python src/evaluation.py

# Output files:
# - reports/scorecard.json
# - reports/retrieval_metrics.json
# - reports/generation_metrics.json
```

## Manual Evaluation Checklist

For final validation, manually verify:

- [ ] 20 random Q&A responses have correct citations
- [ ] 10 RCA cases have plausible ranked causes
- [ ] 5 anomaly detections match visual inspection
- [ ] "Insufficient evidence" triggers correctly for out-of-domain queries
- [ ] No hallucinated spec references

## Reporting

Scorecard includes:
- All 5 KPIs with actual vs target
- Pass/fail status per metric
- Overall pass count
- Timestamp and commit hash
- Dataset size used

## Limitations

- TeleQnA MCQ accuracy is proxy for real-world correctness
- Faithfulness uses heuristic scoring (not perfect)
- Human evaluation still recommended for final validation
- Synthetic anomaly data may not reflect real patterns
