"""
RCA (Root Cause Analysis) Engine
Rule-based candidate generation with retrieval-backed scoring
"""
import yaml
import re
from typing import List, Dict, Any, Tuple
from pathlib import Path

from config import RCA_TOP_CAUSES, MIN_EVIDENCE_SCORE


class RCAEngine:
    """Root Cause Analysis engine with rules + retrieval scoring"""

    def __init__(self, rules_path: str = None):
        self.rules = []
        self.symptom_aliases = {
            "high_prb": "high_prb_utilization",
            "prb_high": "high_prb_utilization",
            "cell_congestion": "high_prb_utilization",
            "low_tp": "low_throughput",
            "throughput_low": "low_throughput",
            "throughput_degradation": "low_throughput",
            "high_bler": "high_bler",
            "bler_high": "high_bler",
            "ho_failure": "high_handover_failure",
            "handover_failure": "high_handover_failure",
            "handover_failures": "high_handover_failure",
            "rsrp_drop": "rsrp_drop",
            "rsrp_degradation": "rsrp_drop",
            "high_latency": "high_latency",
            "latency_high": "high_latency",
            "packet_loss": "high_packet_loss",
            "packet_loss_high": "high_packet_loss",
            "rrc_failure": "rrc_setup_failure",
            "setup_failure": "rrc_setup_failure",
            "rrc_setup_failure": "rrc_setup_failure"
        }
        self.alarm_to_symptom = {
            "cell_congestion": "high_prb_utilization",
            "high_bler": "high_bler",
            "handover_failure": "high_handover_failure",
            "rrc_setup_failure": "rrc_setup_failure",
            "high_latency": "high_latency",
            "packet_loss": "high_packet_loss",
            "rsrp_degradation": "rsrp_drop",
            "coverage_degradation": "rsrp_drop",
            "low_throughput": "low_throughput"
        }

        if rules_path:
            self.load_rules(rules_path)
        else:
            self.load_default_rules()

    def load_rules(self, rules_path: str):
        """Load RCA rules from YAML file"""
        path = Path(rules_path)
        if path.exists():
            with open(path, 'r') as f:
                self.rules = yaml.safe_load(f) or []
            print(f"Loaded {len(self.rules)} RCA rules from {rules_path}")
        else:
            print(f"Rules file not found at {rules_path}, using default rules")
            self.load_default_rules()

    def load_default_rules(self):
        """Load default RCA rules"""
        self.rules = [
            {
                "rule_id": "R001",
                "if_symptoms": ["high_prb_utilization", "low_throughput"],
                "candidate_cause": "Cell congestion / capacity saturation",
                "base_score": 0.85,
                "diagnostic_checks": [
                    "Check active user count during peak hours",
                    "Review scheduling policy configuration",
                    "Evaluate carrier aggregation status",
                    "Check PRB allocation per user"
                ],
                "suggested_actions": [
                    "Consider adding carrier capacity",
                    "Review traffic steering policies",
                    "Check for background traffic patterns"
                ]
            },
            {
                "rule_id": "R002",
                "if_symptoms": ["high_bler", "low_throughput"],
                "candidate_cause": "Poor radio quality / interference",
                "base_score": 0.80,
                "diagnostic_checks": [
                    "Check neighbor cell interference levels",
                    "Verify antenna tilt and azimuth",
                    "Review RSRQ/SINR distribution",
                    "Check for external interference sources"
                ],
                "suggested_actions": [
                    "Perform interference scan",
                    "Adjust antenna parameters",
                    "Review power control settings"
                ]
            },
            {
                "rule_id": "R003",
                "if_symptoms": ["high_handover_failure", "rsrp_drop"],
                "candidate_cause": "Mobility / coverage boundary issue",
                "base_score": 0.82,
                "diagnostic_checks": [
                    "Audit neighbor relation list",
                    "Check HO threshold parameters",
                    "Verify coverage overlap between cells",
                    "Review handover success rate trends"
                ],
                "suggested_actions": [
                    "Optimize handover parameters",
                    "Update neighbor relations",
                    "Check for coverage holes"
                ]
            },
            {
                "rule_id": "R004",
                "if_symptoms": ["high_prb_utilization", "high_bler"],
                "candidate_cause": "Interference-limited cell",
                "base_score": 0.78,
                "diagnostic_checks": [
                    "Check uplink interference levels",
                    "Review adjacent channel interference",
                    "Verify frequency planning",
                    "Check for passive intermodulation"
                ],
                "suggested_actions": [
                    "Review frequency allocation",
                    "Check for external interferers",
                    "Consider interference coordination"
                ]
            },
            {
                "rule_id": "R005",
                "if_symptoms": ["high_latency", "high_packet_loss"],
                "candidate_cause": "Backhaul transport issue",
                "base_score": 0.75,
                "diagnostic_checks": [
                    "Check backhaul utilization",
                    "Review transport error rates",
                    "Verify QoS configuration",
                    "Check for packet discards"
                ],
                "suggested_actions": [
                    "Review backhaul capacity",
                    "Check transport equipment status",
                    "Verify QoS markings"
                ]
            },
            {
                "rule_id": "R006",
                "if_symptoms": ["rrc_setup_failure", "high_prb_utilization"],
                "candidate_cause": "RRC connection limit reached",
                "base_score": 0.72,
                "diagnostic_checks": [
                    "Check RRC connection limit",
                    "Review admission control settings",
                    "Verify UE capacity limits",
                    "Check for signaling storms"
                ],
                "suggested_actions": [
                    "Review RRC configuration",
                    "Check for abnormal signaling",
                    "Consider capacity expansion"
                ]
            },
            {
                "rule_id": "R007",
                "if_symptoms": ["low_throughput", "high_latency"],
                "candidate_cause": "Core network bottleneck",
                "base_score": 0.68,
                "diagnostic_checks": [
                    "Check S1 interface statistics",
                    "Review core network latency",
                    "Verify UPF/SGW load",
                    "Check for congestion in core"
                ],
                "suggested_actions": [
                    "Coordinate with core team",
                    "Review end-to-end path",
                    "Check transport routing"
                ]
            },
            {
                "rule_id": "R008",
                "if_symptoms": ["high_bler", "high_handover_failure"],
                "candidate_cause": "Radio link degradation",
                "base_score": 0.70,
                "diagnostic_checks": [
                    "Check radio link failure rate",
                    "Review coverage maps",
                    "Verify power settings",
                    "Check for hardware issues"
                ],
                "suggested_actions": [
                    "Perform drive test",
                    "Check RF hardware",
                    "Review power configuration"
                ]
            },
            {
                "rule_id": "R009",
                "if_symptoms": ["high_prb_utilization"],
                "candidate_cause": "High traffic demand",
                "base_score": 0.65,
                "diagnostic_checks": [
                    "Check traffic trends",
                    "Review subscriber count",
                    "Verify application mix",
                    "Check for traffic spikes"
                ],
                "suggested_actions": [
                    "Review capacity planning",
                    "Consider load balancing",
                    "Check for events causing spikes"
                ]
            },
            {
                "rule_id": "R010",
                "if_symptoms": ["rsrp_drop", "low_throughput"],
                "candidate_cause": "Weak coverage area",
                "base_score": 0.73,
                "diagnostic_checks": [
                    "Check RSRP distribution",
                    "Review coverage predictions",
                    "Verify antenna parameters",
                    "Check for new obstructions"
                ],
                "suggested_actions": [
                    "Perform coverage optimization",
                    "Consider small cell addition",
                    "Review antenna tilt"
                ]
            },
            {
                "rule_id": "R011",
                "if_symptoms": ["high_packet_loss"],
                "candidate_cause": "Network congestion or equipment issue",
                "base_score": 0.60,
                "diagnostic_checks": [
                    "Check buffer utilization",
                    "Review error counters",
                    "Verify link status",
                    "Check for packet discards"
                ],
                "suggested_actions": [
                    "Review queue management",
                    "Check equipment health",
                    "Verify link capacity"
                ]
            },
            {
                "rule_id": "R012",
                "if_symptoms": ["rrc_setup_failure"],
                "candidate_cause": "RACH configuration issue",
                "base_score": 0.67,
                "diagnostic_checks": [
                    "Check RACH configuration",
                    "Review preamble detection",
                    "Verify power ramping settings",
                    "Check for RACH congestion"
                ],
                "suggested_actions": [
                    "Optimize RACH parameters",
                    "Review coverage for RACH",
                    "Check for interference"
                ]
            },
            {
                "rule_id": "R013",
                "if_symptoms": ["high_handover_failure"],
                "candidate_cause": "Handover parameter misconfiguration",
                "base_score": 0.71,
                "diagnostic_checks": [
                    "Check A3/A5 offsets",
                    "Review TTT settings",
                    "Verify hysteresis values",
                    "Check neighbor cell priorities"
                ],
                "suggested_actions": [
                    "Optimize HO parameters",
                    "Review mobility robustness",
                    "Check for ping-pong effects"
                ]
            },
            {
                "rule_id": "R014",
                "if_symptoms": ["high_bler"],
                "candidate_cause": "MCS selection issue or interference",
                "base_score": 0.64,
                "diagnostic_checks": [
                    "Check CQI distribution",
                    "Review MCS statistics",
                    "Verify link adaptation",
                    "Check for fast fading"
                ],
                "suggested_actions": [
                    "Review link adaptation algorithm",
                    "Check for interference patterns",
                    "Verify channel estimation"
                ]
            },
            {
                "rule_id": "R015",
                "if_symptoms": ["high_latency", "high_prb_utilization"],
                "candidate_cause": "Scheduling delay due to congestion",
                "base_score": 0.69,
                "diagnostic_checks": [
                    "Check scheduling statistics",
                    "Review queue depths",
                    "Verify priority handling",
                    "Check for buffer bloat"
                ],
                "suggested_actions": [
                    "Review scheduler configuration",
                    "Optimize QoS handling",
                    "Check for scheduling fairness"
                ]
            }
        ]
        print(f"Loaded {len(self.rules)} default RCA rules")

    def _normalize_token(self, value: Any) -> str:
        """Normalize free-form text to token format used by symptoms/rules."""
        if value is None:
            return ""
        token = str(value).strip().lower()
        token = re.sub(r"[^a-z0-9]+", "_", token)
        token = re.sub(r"_+", "_", token).strip("_")
        return token

    def normalize_symptoms(self, raw_symptoms: List[str]) -> List[str]:
        """Normalize symptom names using aliases"""
        normalized = []
        for symptom in raw_symptoms:
            symptom_lower = self._normalize_token(symptom)
            if not symptom_lower:
                continue
            normalized_symptom = self.symptom_aliases.get(symptom_lower, symptom_lower)
            if normalized_symptom not in normalized:
                normalized.append(normalized_symptom)
        return normalized

    def extract_symptoms_from_alarms(self, alarms: List[str]) -> List[str]:
        """Extract normalized symptoms from alarm names/codes."""
        symptoms = []
        for alarm in alarms:
            token = self._normalize_token(alarm)
            if not token:
                continue

            if token in self.alarm_to_symptom:
                symptoms.append(self.alarm_to_symptom[token])
                continue

            if "congestion" in token or ("prb" in token and "high" in token):
                symptoms.append("high_prb_utilization")
            if "bler" in token:
                symptoms.append("high_bler")
            if "handover" in token and ("fail" in token or "failure" in token):
                symptoms.append("high_handover_failure")
            if "rrc" in token and ("setup" in token or "failure" in token):
                symptoms.append("rrc_setup_failure")
            if "latency" in token or "delay" in token:
                symptoms.append("high_latency")
            if "packet" in token and "loss" in token:
                symptoms.append("high_packet_loss")
            if "rsrp" in token and ("drop" in token or "degrad" in token or "low" in token):
                symptoms.append("rsrp_drop")
            if "throughput" in token and ("drop" in token or "low" in token or "degrad" in token):
                symptoms.append("low_throughput")

        return self.normalize_symptoms(symptoms)

    def extract_symptoms_from_kpis(self, kpis: Dict[str, float],
                                    thresholds: Dict[str, float] = None) -> List[str]:
        """Extract symptoms from KPI values"""
        if thresholds is None:
            thresholds = {
                "prb_utilization": 80.0,
                "throughput": 20.0,  # Low threshold
                "bler": 10.0,
                "handover_failure": 5.0,
                "latency": 50.0,
                "packet_loss": 1.0,
                "rsrp": -110.0,  # Low threshold (dBm)
                "rrc_setup_failure": 2.0
            }

        symptoms = []

        for kpi_name, kpi_value in kpis.items():
            kpi_lower = self._normalize_token(kpi_name)
            if not kpi_lower:
                continue
            try:
                kpi_numeric = float(kpi_value)
            except (TypeError, ValueError):
                continue

            # Check high thresholds
            if "prb" in kpi_lower and kpi_numeric > thresholds.get("prb_utilization", 80):
                symptoms.append("high_prb_utilization")
            elif "bler" in kpi_lower and kpi_numeric > thresholds.get("bler", 10):
                symptoms.append("high_bler")
            elif "latency" in kpi_lower or "delay" in kpi_lower:
                if kpi_numeric > thresholds.get("latency", 50):
                    symptoms.append("high_latency")
            elif "packet_loss" in kpi_lower and kpi_numeric > thresholds.get("packet_loss", 1):
                symptoms.append("high_packet_loss")
            elif "handover" in kpi_lower or "ho_" in kpi_lower:
                if kpi_numeric > thresholds.get("handover_failure", 5):
                    symptoms.append("high_handover_failure")
            elif "rrc" in kpi_lower and "failure" in kpi_lower:
                if kpi_numeric > thresholds.get("rrc_setup_failure", 2):
                    symptoms.append("rrc_setup_failure")

            # Check low thresholds (inverse)
            elif "throughput" in kpi_lower and kpi_numeric < thresholds.get("throughput", 20):
                symptoms.append("low_throughput")
            elif "rsrp" in kpi_lower and kpi_numeric < thresholds.get("rsrp", -110):
                symptoms.append("rsrp_drop")

        return self.normalize_symptoms(symptoms)

    def match_rules(self, symptoms: List[str]) -> List[Dict[str, Any]]:
        """Match symptoms against rules to get candidate causes"""
        candidates = {}

        for rule in self.rules:
            rule_symptoms = rule.get("if_symptoms", [])

            # Count matching symptoms
            matches = sum(1 for s in symptoms if s in rule_symptoms)

            if matches > 0:
                cause = rule.get("candidate_cause", "Unknown")

                if cause not in candidates:
                    candidates[cause] = {
                        "rule_id": rule.get("rule_id"),
                        "candidate_cause": cause,
                        "base_score": rule.get("base_score", 0.5),
                        "rule_symptom_count": len(rule_symptoms),
                        "matching_symptoms": [],
                        "diagnostic_checks": rule.get("diagnostic_checks", []),
                        "suggested_actions": rule.get("suggested_actions", [])
                    }

                candidates[cause]["matching_symptoms"].extend(
                    [s for s in symptoms if s in rule_symptoms]
                )

        for candidate in candidates.values():
            candidate["matching_symptoms"] = list(dict.fromkeys(candidate["matching_symptoms"]))

        return list(candidates.values())

    def score_candidates(self, candidates: List[Dict[str, Any]],
                         evidence_scores: Dict[str, float]) -> List[Dict[str, Any]]:
        """Score candidates combining rule score and evidence support"""
        evidence_scores = evidence_scores or {}
        for candidate in candidates:
            cause_key = candidate["candidate_cause"].lower()

            # Evidence score from retrieval
            evidence_score = 0.0
            for evidence_key, score in evidence_scores.items():
                if any(word in evidence_key.lower() for word in cause_key.split()):
                    evidence_score = max(evidence_score, score)

            # Consistency bonus for multiple matching symptoms
            num_symptoms = len(set(candidate.get("matching_symptoms", [])))
            consistency_bonus = min(0.1 * num_symptoms, 0.15)
            rule_symptom_count = max(int(candidate.get("rule_symptom_count", 1)), 1)
            match_ratio = min(num_symptoms / rule_symptom_count, 1.0)

            # Final score
            candidate["total_score"] = (
                0.45 * candidate["base_score"] +
                0.30 * evidence_score +
                0.20 * match_ratio +
                0.05 * consistency_bonus
            )
            candidate["total_score"] = min(max(candidate["total_score"], 0.0), 1.0)
            candidate["confidence"] = candidate["total_score"]

        # Sort by total score
        candidates.sort(key=lambda x: x["total_score"], reverse=True)

        return candidates

    def analyze(self, alarms: List[str] = None, kpis: Dict[str, float] = None,
                context: Dict[str, str] = None) -> Dict[str, Any]:
        """
        Full RCA analysis pipeline

        Args:
            alarms: List of alarm names/codes
            kpis: Dictionary of KPI name -> value
            context: Optional context (cell_id, vendor, etc.)

        Returns:
            RCA result with ranked causes
        """
        # Extract symptoms
        symptoms = []

        if alarms:
            symptoms.extend(self.extract_symptoms_from_alarms(alarms))

        if kpis:
            kpi_symptoms = self.extract_symptoms_from_kpis(kpis)
            symptoms.extend(kpi_symptoms)

        # Normalize
        symptoms = self.normalize_symptoms(symptoms)

        if not symptoms:
            return {
                "causes": [],
                "summary": "No matching symptoms detected. Please provide alarms or KPI values.",
                "symptoms_detected": [],
                "limitations": "Insufficient input data for analysis"
            }

        # Match rules
        candidates = self.match_rules(symptoms)
        if not candidates:
            return {
                "causes": [],
                "summary": f"Detected symptoms ({', '.join(symptoms)}) but no RCA rule matched.",
                "symptoms_detected": symptoms,
                "limitations": "Rules coverage gap; add/extend RCA rules for these symptoms",
                "context": context or {}
            }

        # Score candidates (evidence scores will be added by retrieval layer)
        candidates = self.score_candidates(candidates, {})

        # Return top causes
        top_causes = candidates[:RCA_TOP_CAUSES]

        return {
            "causes": top_causes,
            "summary": f"Analyzed {len(symptoms)} symptoms, found {len(candidates)} candidate causes",
            "symptoms_detected": symptoms,
            "limitations": "Rule-based analysis; verify with domain expertise",
            "context": context or {}
        }


if __name__ == "__main__":
    engine = RCAEngine()

    # Test with sample data
    test_result = engine.analyze(
        alarms=["Cell Congestion"],
        kpis={"prb_utilization": 94.0, "throughput": 8.2, "bler": 15.0}
    )

    print("\n=== RCA Test Result ===")
    print(f"Symptoms: {test_result['symptoms_detected']}")
    print(f"Summary: {test_result['summary']}")
    print("\nTop Causes:")
    for i, cause in enumerate(test_result['causes'], 1):
        print(f"  {i}. {cause['candidate_cause']} (score: {cause['total_score']:.2f})")
