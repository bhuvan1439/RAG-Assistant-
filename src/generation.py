"""
LLM Generation Module with Grounded Prompts
Handles Q&A, RCA, and Anomaly response generation
"""
import json
import os
from typing import List, Dict, Any, Optional
from groq import Groq

from config import (
    GROQ_API_KEY, GROQ_MODEL, TEMPERATURE, MAX_TOKENS
)


class GroundedGenerator:
    """LLM generator with strict grounding and citation enforcement"""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or GROQ_API_KEY
        self.model = GROQ_MODEL
        self.temperature = TEMPERATURE
        self.max_tokens = MAX_TOKENS

        if self.api_key:
            self.client = Groq(api_key=self.api_key)
        else:
            self.client = None
            print("Warning: No Groq API key provided. Generation will use mock responses.")

    def generate_qa_response(self, query: str, contexts: List[Dict[str, Any]],
                             response_style: str = "standard",
                             strict_evidence: bool = False,
                             min_citations: int = 1) -> Dict[str, Any]:
        """
        Generate grounded Q&A response with citations

        Args:
            query: User question
            contexts: Retrieved context chunks
            response_style: concise | standard | deep
            strict_evidence: Enforce stricter evidence grounding in prompt
            min_citations: Minimum citation count expected in grounded answers

        Returns:
            Structured response with answer, citations, confidence
        """
        if not self.client:
            return self._mock_qa_response(
                query, contexts, min_citations=min_citations, strict_evidence=strict_evidence
            )

        # Build prompt with contexts
        prompt = self._build_qa_prompt(
            query,
            contexts,
            response_style=response_style,
            strict_evidence=strict_evidence,
            min_citations=min_citations
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a telecom RAN expert assistant. Answer ONLY using the provided context. Cite evidence with [chunk N] markers. If context is insufficient, say 'Insufficient evidence in retrieved sources.' Respond in valid JSON format."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                response_format={"type": "json_object"}
            )

            result = json.loads(response.choices[0].message.content)

            # Add metadata
            result["use_case"] = "qna"
            result["evidence"] = self._extract_evidence(contexts, result.get("citations", []))
            result["insufficient_evidence"] = result.get("insufficient_evidence", False)
            result["response_style"] = response_style
            result["strict_evidence"] = strict_evidence

            return result

        except Exception as e:
            print(f"Generation error: {e}")
            return self._mock_qa_response(
                query, contexts, min_citations=min_citations, strict_evidence=strict_evidence
            )

    def _build_qa_prompt(self, query: str, contexts: List[Dict[str, Any]],
                         response_style: str = "standard",
                         strict_evidence: bool = False,
                         min_citations: int = 1) -> str:
        """Build Q&A prompt with contexts"""
        context_text = ""
        for i, ctx in enumerate(contexts, 1):
            context_text += f"""
[chunk {i}] Source: {ctx.get('source_name', 'Unknown')}, Section: {ctx.get('section', 'N/A')}
{ctx.get('chunk_text', '')}
"""

        style_instruction_map = {
            "concise": "Keep the answer compact (3-5 bullets or short paragraph).",
            "standard": "Provide a balanced technical explanation.",
            "deep": "Provide a deeper expert-level explanation with steps, assumptions, and implications."
        }
        style_instruction = style_instruction_map.get(response_style, style_instruction_map["standard"])
        strict_instruction = (
            f"- Include at least {max(min_citations, 1)} citations unless evidence is insufficient\n"
            "- Every major claim must be tied to a citation\n"
            "- Do not provide uncited technical claims\n"
        ) if strict_evidence else ""

        prompt = f"""You are a telecom RAN expert assistant.

CONTEXT (retrieved evidence):
{context_text}

USER QUESTION: {query}

RULES:
- Answer ONLY using the context above
- Cite evidence with [chunk N] markers after each claim
- If context is insufficient, respond: "Insufficient evidence in retrieved sources."
- Do not use outside knowledge
- {style_instruction}
{strict_instruction}

RESPOND IN VALID JSON:
{{
    "answer": "your answer with [chunk N] citations",
    "citations": ["chunk 1", "chunk 2"],
    "confidence": 0.0-1.0,
    "insufficient_evidence": false
}}
"""
        return prompt

    def generate_rca_response(self, symptoms: List[str], rule_candidates: List[Dict[str, Any]],
                              contexts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generate RCA response with ranked causes

        Args:
            symptoms: Detected symptoms
            rule_candidates: Candidate causes from rules
            contexts: Retrieved evidence chunks

        Returns:
            Structured RCA response with ranked causes
        """
        if not self.client:
            return self._mock_rca_response(symptoms, rule_candidates, contexts)

        prompt = self._build_rca_prompt(symptoms, rule_candidates, contexts)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a RAN troubleshooting assistant. Rank likely causes using 'likely' language, never absolute. Include next diagnostic checks. Respond in valid JSON format."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                response_format={"type": "json_object"}
            )

            result = json.loads(response.choices[0].message.content)

            # Add metadata
            result["use_case"] = "rca"
            result["evidence"] = self._extract_evidence(contexts, result.get("citations", []))

            return result

        except Exception as e:
            print(f"RCA generation error: {e}")
            return self._mock_rca_response(symptoms, rule_candidates, contexts)

    def _build_rca_prompt(self, symptoms: List[str], rule_candidates: List[Dict[str, Any]],
                          contexts: List[Dict[str, Any]]) -> str:
        """Build RCA prompt"""
        symptoms_text = ", ".join(symptoms)

        candidates_text = ""
        for i, cand in enumerate(rule_candidates[:5], 1):
            candidates_text += f"{i}. {cand.get('candidate_cause', 'Unknown')} (base score: {cand.get('base_score', 0)})\n"

        context_text = ""
        for i, ctx in enumerate(contexts, 1):
            context_text += f"""
[chunk {i}] Source: {ctx.get('source_name', 'Unknown')}
{ctx.get('chunk_text', '')[:500]}
"""

        prompt = f"""You are a RAN troubleshooting assistant.

SYMPTOMS DETECTED: {symptoms_text}

CANDIDATE CAUSES (from rules):
{candidates_text}

EVIDENCE:
{context_text}

TASK:
Rank the TOP 3 likely causes. For each, provide:
- cause name
- confidence (0-1)
- why it's likely (reference evidence)
- next diagnostic checks

RULES:
- Never output a single absolute cause - use "likely" language
- Distinguish "likely cause" vs "confirmed cause"
- Always include verification steps
- Cite evidence with [chunk N]

RESPOND IN VALID JSON:
{{
    "causes": [
        {{
            "cause_name": "...",
            "confidence": 0.0-1.0,
            "why_likely": "...",
            "supporting_signals": ["symptom1", "symptom2"],
            "next_checks": ["check1", "check2"],
            "evidence_citations": ["chunk 1"]
        }}
    ],
    "summary": "brief overview",
    "limitations": "any assumptions"
}}
"""
        return prompt

    def generate_anomaly_response(self, anomaly_result: Dict[str, Any],
                                   contexts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generate anomaly explanation with recommendations

        Args:
            anomaly_result: Detected anomaly details
            contexts: Retrieved evidence chunks

        Returns:
            Structured anomaly response
        """
        if not self.client:
            return self._mock_anomaly_response(anomaly_result, contexts)

        prompt = self._build_anomaly_prompt(anomaly_result, contexts)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a RAN performance analyst. Explain anomalies in operational terms with actionable recommendations. Respond in valid JSON format."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                response_format={"type": "json_object"}
            )

            result = json.loads(response.choices[0].message.content)

            # Add metadata
            result["use_case"] = "anomaly"
            result["evidence"] = self._extract_evidence(contexts, result.get("citations", []))

            return result

        except Exception as e:
            print(f"Anomaly generation error: {e}")
            return self._mock_anomaly_response(anomaly_result, contexts)

    def _build_anomaly_prompt(self, anomaly_result: Dict[str, Any],
                               contexts: List[Dict[str, Any]]) -> str:
        """Build anomaly prompt"""
        context_text = ""
        for i, ctx in enumerate(contexts, 1):
            context_text += f"""
[chunk {i}] Source: {ctx.get('source_name', 'Unknown')}
{ctx.get('chunk_text', '')[:500]}
"""

        prompt = f"""An anomaly was detected:

- KPI: {anomaly_result.get('kpi_name', 'Unknown')}
- Window: {anomaly_result.get('window', {}).get('start', 'N/A')} to {anomaly_result.get('window', {}).get('end', 'N/A')}
- Severity: {anomaly_result.get('severity', 'N/A')}
- Pattern: {anomaly_result.get('pattern_summary', 'N/A')}
- Z-Score: {anomaly_result.get('z_score', 0):.2f}

EVIDENCE:
{context_text}

TASK:
Explain:
1. Likely operational meaning
2. 2-3 recommended actions
3. Assumptions/limitations

RESPOND IN VALID JSON:
{{
    "likely_meaning": "...",
    "recommended_actions": ["action1", "action2"],
    "assumptions_limitations": "...",
    "citations": ["chunk 1", "chunk 2"],
    "confidence": 0.0-1.0
}}
"""
        return prompt

    def _extract_evidence(self, contexts: List[Dict[str, Any]],
                          citation_ids: List[str]) -> List[Dict[str, Any]]:
        """Extract evidence snippets from cited chunks"""
        evidence = []

        for cited in citation_ids:
            # Parse citation (e.g., "chunk 1" -> index 0)
            try:
                idx = int(cited.split()[-1]) - 1
                if 0 <= idx < len(contexts):
                    ctx = contexts[idx]
                    evidence.append({
                        "chunk_id": ctx.get("chunk_id", ""),
                        "source": ctx.get("source_name", ""),
                        "section": ctx.get("section", ""),
                        "snippet": ctx.get("chunk_text", "")[:300]
                    })
            except (ValueError, IndexError):
                continue

        return evidence

    # Mock responses for testing without API
    def _mock_qa_response(self, query: str, contexts: List[Dict[str, Any]],
                          min_citations: int = 1,
                          strict_evidence: bool = False) -> Dict[str, Any]:
        """Mock Q&A response for testing"""
        if not contexts:
            return {
                "use_case": "qna",
                "answer": "Insufficient evidence in retrieved sources.",
                "citations": [],
                "confidence": 0.0,
                "insufficient_evidence": True,
                "evidence": [],
                "strict_evidence": strict_evidence
            }

        mock_citations = [f"chunk {i}" for i in range(1, min(max(min_citations, 1), len(contexts)) + 1)]
        return {
            "use_case": "qna",
            "answer": f"Based on retrieved context [{mock_citations[0]}], {query[:50]}... [Mock response - configure Groq API for real answers]",
            "citations": mock_citations if contexts else [],
            "confidence": 0.5,
            "insufficient_evidence": False,
            "evidence": self._extract_evidence(contexts, mock_citations) if contexts else [],
            "strict_evidence": strict_evidence
        }

    def _mock_rca_response(self, symptoms: List[str], rule_candidates: List[Dict[str, Any]],
                           contexts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Mock RCA response"""
        causes = []
        for i, cand in enumerate(rule_candidates[:3], 1):
            causes.append({
                "cause_name": cand.get("candidate_cause", f"Cause {i}"),
                "confidence": 0.9 - (i * 0.15),
                "why_likely": f"Symptoms match pattern [chunk {i}]",
                "supporting_signals": symptoms[:3],
                "next_checks": cand.get("diagnostic_checks", ["Check configuration", "Review logs"]),
                "evidence_citations": [f"chunk {i}"]
            })

        return {
            "use_case": "rca",
            "causes": causes,
            "summary": f"Analysis based on {len(symptoms)} symptoms",
            "limitations": "Mock response - configure Groq API",
            "evidence": self._extract_evidence(contexts, ["chunk 1", "chunk 2", "chunk 3"])
        }

    def _mock_anomaly_response(self, anomaly_result: Dict[str, Any],
                                contexts: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Mock anomaly response"""
        return {
            "use_case": "anomaly",
            "likely_meaning": f"Detected {anomaly_result.get('severity', 'significant')} anomaly in {anomaly_result.get('kpi_name', 'KPI')} [chunk 1]",
            "recommended_actions": [
                "Check related KPIs for correlation",
                "Review recent configuration changes",
                "Monitor for persistence"
            ],
            "assumptions_limitations": "Analysis based on statistical detection; verify with domain expertise",
            "citations": ["chunk 1"],
            "confidence": 0.6,
            "evidence": self._extract_evidence(contexts, ["chunk 1"]) if contexts else []
        }


if __name__ == "__main__":
    print("Grounded Generator module loaded")
    print(f"Model: {GROQ_MODEL}")
    print(f"API Key configured: {'Yes' if GROQ_API_KEY else 'No (mock mode)'}")
