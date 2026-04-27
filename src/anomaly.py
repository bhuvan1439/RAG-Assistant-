"""
Anomaly Detection Engine
Z-score based detection with telecom interpretation
"""
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

from config import (
    ANOMALY_ZSCORE_THRESHOLD, ANOMALY_MIN_CONSECUTIVE, ROLLING_WINDOW
)


class AnomalyDetector:
    """KPI anomaly detection with rolling Z-score"""

    def __init__(self, zscore_threshold: float = None,
                 min_consecutive: int = None,
                 rolling_window: int = None):
        self.zscore_threshold = zscore_threshold or ANOMALY_ZSCORE_THRESHOLD
        self.min_consecutive = min_consecutive or ANOMALY_MIN_CONSECUTIVE
        self.rolling_window = rolling_window or ROLLING_WINDOW

        # KPI-specific thresholds
        self.kpi_direction = {
            "throughput": "higher_is_better",
            "prb_utilization": "lower_is_better",
            "bler": "lower_is_better",
            "latency": "lower_is_better",
            "packet_loss": "lower_is_better",
            "rsrp": "higher_is_better",
            "sinr": "higher_is_better",
            "handover_success": "higher_is_better",
            "rrc_setup_success": "higher_is_better"
        }

    def detect_zscore(self, values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect anomalies using rolling Z-score

        Args:
            values: Array of KPI values

        Returns:
            z_scores: Z-score for each point
            is_anomaly: Boolean array indicating anomalies
        """
        if len(values) < self.rolling_window + 1:
            # Not enough data for rolling window
            mean = np.mean(values)
            std = np.std(values)
            if std == 0:
                return np.zeros_like(values), np.zeros_like(values, dtype=bool)
            z_scores = np.abs((values - mean) / std)
            return z_scores, z_scores > self.zscore_threshold

        z_scores = np.zeros_like(values, dtype=float)
        is_anomaly = np.zeros_like(values, dtype=bool)

        for i in range(len(values)):
            # Get rolling window
            start = max(0, i - self.rolling_window)
            window = values[start:i+1]

            mean = np.mean(window)
            std = np.std(window)

            if std > 0:
                z_scores[i] = abs((values[i] - mean) / std)
            else:
                z_scores[i] = 0

            is_anomaly[i] = z_scores[i] > self.zscore_threshold

        return z_scores, is_anomaly

    def filter_consecutive_anomalies(self, is_anomaly: np.ndarray) -> np.ndarray:
        """Filter to require minimum consecutive anomalous points"""
        if self.min_consecutive <= 1:
            return is_anomaly

        filtered = np.zeros_like(is_anomaly, dtype=bool)
        consecutive_count = 0

        # Forward pass
        for i in range(len(is_anomaly)):
            if is_anomaly[i]:
                consecutive_count += 1
            else:
                if consecutive_count >= self.min_consecutive:
                    filtered[i - consecutive_count:i] = True
                consecutive_count = 0

        # Handle end of array
        if consecutive_count >= self.min_consecutive:
            filtered[-consecutive_count:] = True

        return filtered

    def find_anomaly_windows(self, is_anomaly: np.ndarray,
                              timestamps: np.ndarray = None) -> List[Dict[str, Any]]:
        """Find contiguous anomaly windows"""
        windows = []

        in_anomaly = False
        start_idx = 0

        for i in range(len(is_anomaly)):
            if is_anomaly[i] and not in_anomaly:
                # Start of anomaly window
                in_anomaly = True
                start_idx = i
            elif not is_anomaly[i] and in_anomaly:
                # End of anomaly window
                window = {
                    "start_idx": start_idx,
                    "end_idx": i - 1,
                    "start": str(timestamps[start_idx]) if timestamps is not None else start_idx,
                    "end": str(timestamps[i-1]) if timestamps is not None else i - 1,
                    "duration_points": i - start_idx
                }
                windows.append(window)
                in_anomaly = False

        # Handle anomaly extending to end
        if in_anomaly:
            window = {
                "start_idx": start_idx,
                "end_idx": len(is_anomaly) - 1,
                "start": str(timestamps[start_idx]) if timestamps is not None else start_idx,
                "end": str(timestamps[-1]) if timestamps is not None else len(is_anomaly) - 1,
                "duration_points": len(is_anomaly) - start_idx
            }
            windows.append(window)

        return windows

    def calculate_severity(self, z_scores: np.ndarray,
                           is_anomaly: np.ndarray) -> str:
        """Calculate overall severity based on max z-score"""
        if not np.any(is_anomaly):
            return "NONE"

        max_z = np.max(z_scores[is_anomaly])

        if max_z >= 5.0:
            return "HIGH"
        elif max_z >= 3.5:
            return "MEDIUM"
        else:
            return "LOW"

    def determine_direction(self, values: np.ndarray,
                            is_anomaly: np.ndarray) -> str:
        """Determine if anomaly is up or down direction"""
        if not np.any(is_anomaly):
            return "none"

        anomaly_values = values[is_anomaly]
        normal_values = values[~is_anomaly]

        if len(normal_values) == 0:
            return "unknown"

        avg_anomaly = np.mean(anomaly_values)
        avg_normal = np.mean(normal_values)

        if avg_anomaly > avg_normal:
            return "up"
        else:
            return "down"

    def interpret_pattern(self, kpi_name: str, direction: str,
                          severity: str, z_scores: np.ndarray,
                          is_anomaly: np.ndarray) -> Dict[str, Any]:
        """Interpret anomaly pattern in telecom terms"""
        kpi_lower = kpi_name.lower()

        # Determine pattern type
        pattern_summary = ""
        likely_causes = []
        recommended_actions = []

        # Get magnitude
        if direction == "down":
            magnitude = "drop"
        elif direction == "up":
            magnitude = "spike"
        else:
            magnitude = "variation"

        # KPI-specific interpretation
        if "throughput" in kpi_lower:
            if direction == "down":
                pattern_summary = f"Sudden throughput degradation ({magnitude})"
                likely_causes = [
                    "Cell congestion / high PRB utilization",
                    "Radio interference",
                    "Backhaul bottleneck",
                    "Core network issue"
                ]
                recommended_actions = [
                    "Check PRB utilization during anomaly window",
                    "Review BLER and SINR trends",
                    "Check backhaul utilization",
                    "Verify no recent configuration changes"
                ]
            else:
                pattern_summary = f"Unusual throughput spike ({magnitude})"
                likely_causes = [
                    "Measurement artifact",
                    "Traffic burst from specific user/application",
                    "Scheduler behavior change"
                ]
                recommended_actions = [
                    "Verify measurement accuracy",
                    "Check user-level statistics",
                    "Review scheduler logs"
                ]

        elif "bler" in kpi_lower:
            if direction == "up":
                pattern_summary = f"BLER degradation ({magnitude})"
                likely_causes = [
                    "Radio interference",
                    "Poor coverage (low RSRP/SINR)",
                    "Hardware issue (antenna/RRH)",
                    "Fast fading conditions"
                ]
                recommended_actions = [
                    "Check RSRP and SINR distribution",
                    "Perform interference scan",
                    "Verify RF hardware status",
                    "Review recent drive test results"
                ]

        elif "latency" in kpi_lower or "delay" in kpi_lower:
            if direction == "up":
                pattern_summary = f"Latency spike ({magnitude})"
                likely_causes = [
                    "Backhaul congestion",
                    "Core network processing delay",
                    "Transport equipment issue",
                    "Buffer bloat"
                ]
                recommended_actions = [
                    "Check backhaul utilization",
                    "Review transport error rates",
                    "Verify QoS configuration",
                    "Check core network KPIs"
                ]

        elif "prb" in kpi_lower:
            if direction == "up":
                pattern_summary = f"High PRB utilization ({magnitude})"
                likely_causes = [
                    "High traffic demand",
                    "Capacity saturation",
                    "Inefficient scheduling",
                    "Background traffic"
                ]
                recommended_actions = [
                    "Check active user count",
                    "Review traffic patterns",
                    "Verify scheduling policy",
                    "Consider capacity expansion"
                ]

        elif "packet_loss" in kpi_lower:
            if direction == "up":
                pattern_summary = f"Packet loss increase ({magnitude})"
                likely_causes = [
                    "Transport congestion",
                    "Equipment buffer overflow",
                    "Link errors",
                    "QoS misconfiguration"
                ]
                recommended_actions = [
                    "Check transport utilization",
                    "Review error counters",
                    "Verify link status",
                    "Check buffer configuration"
                ]

        elif "rsrp" in kpi_lower:
            if direction == "down":
                pattern_summary = f"RSRP degradation ({magnitude})"
                likely_causes = [
                    "Coverage issue",
                    "Antenna misalignment",
                    "New obstruction",
                    "Hardware degradation"
                ]
                recommended_actions = [
                    "Perform coverage measurement",
                    "Check antenna status",
                    "Review recent site changes",
                    "Verify RF path"
                ]

        elif "handover" in kpi_lower or "ho_" in kpi_lower:
            if direction == "up" and "failure" in kpi_lower:
                pattern_summary = f"Handover failure increase ({magnitude})"
                likely_causes = [
                    "Mobility parameter issue",
                    "Coverage boundary problem",
                    "Neighbor relation missing",
                    "Interference during HO"
                ]
                recommended_actions = [
                    "Review handover parameters",
                    "Check neighbor relations",
                    "Verify coverage overlap",
                    "Analyze HO failure causes"
                ]

        # Default interpretation
        if not pattern_summary:
            pattern_summary = f"Anomalous {magnitude} in {kpi_name}"
            likely_causes = ["Review correlated KPIs", "Check for external factors"]
            recommended_actions = ["Investigate root cause", "Monitor for persistence"]

        return {
            "pattern_summary": pattern_summary,
            "likely_causes": likely_causes[:3],
            "recommended_actions": recommended_actions[:3]
        }

    def analyze(self, df: pd.DataFrame, kpi_column: str = "kpi_value",
                timestamp_column: str = "timestamp",
                cell_id: str = None) -> Dict[str, Any]:
        """
        Full anomaly analysis pipeline

        Args:
            df: DataFrame with KPI time series
            kpi_column: Name of column with KPI values
            timestamp_column: Name of column with timestamps
            cell_id: Optional cell identifier

        Returns:
            Anomaly analysis result
        """
        # Extract values
        values = df[kpi_column].values.astype(float)
        timestamps = df[timestamp_column].values if timestamp_column in df.columns else None

        # Detect anomalies
        z_scores, raw_anomalies = self.detect_zscore(values)
        filtered_anomalies = self.filter_consecutive_anomalies(raw_anomalies)

        # Find windows
        windows = self.find_anomaly_windows(filtered_anomalies, timestamps)

        # Calculate metrics
        severity = self.calculate_severity(z_scores, filtered_anomalies)
        direction = self.determine_direction(values, filtered_anomalies)

        # Get KPI name from dataframe if available
        kpi_name = df.get("kpi_name", [cell_id or "Unknown"]).iloc[0] if "kpi_name" in df.columns else cell_id or "KPI"

        # Interpret pattern
        interpretation = self.interpret_pattern(kpi_name, direction, severity, z_scores, filtered_anomalies)

        # Build result
        anomaly_detected = len(windows) > 0

        result = {
            "anomaly_detected": anomaly_detected,
            "kpi_name": kpi_name,
            "cell_id": cell_id,
            "severity": severity,
            "direction": direction,
            "max_z_score": float(np.max(z_scores)) if anomaly_detected else 0.0,
            "anomaly_windows": windows,
            "pattern_summary": interpretation["pattern_summary"] if anomaly_detected else "No anomaly detected",
            "likely_causes": interpretation["likely_causes"] if anomaly_detected else [],
            "recommended_actions": interpretation["recommended_actions"] if anomaly_detected else [],
            "z_scores": z_scores.tolist(),
            "is_anomaly": filtered_anomalies.tolist(),
            "window": windows[0] if windows else None,
            "assumptions_limitations": "Statistical detection based on rolling Z-score; verify with domain context"
        }

        return result

    def analyze_csv(self, csv_path: str, kpi_column: str = "kpi_value",
                    timestamp_column: str = "timestamp") -> Dict[str, Any]:
        """Analyze anomaly from CSV file"""
        df = pd.read_csv(csv_path)
        return self.analyze(df, kpi_column, timestamp_column)


if __name__ == "__main__":
    # Test with synthetic data
    print("=== Anomaly Detector Test ===")

    # Create synthetic KPI data
    np.random.seed(42)
    n_points = 200

    # Normal throughput around 80 Mbps
    values = np.random.normal(80, 5, n_points)

    # Inject anomaly: throughput drop at points 140-150
    values[140:150] = np.random.normal(25, 3, 10)

    # Create DataFrame
    timestamps = pd.date_range("2024-01-15 10:00", periods=n_points, freq="5min")
    df = pd.DataFrame({
        "timestamp": timestamps,
        "kpi_name": "throughput_mbps",
        "kpi_value": values,
        "cell_id": "CELL_001"
    })

    detector = AnomalyDetector()
    result = detector.analyze(df)

    print(f"Anomaly Detected: {result['anomaly_detected']}")
    print(f"Severity: {result['severity']}")
    print(f"Max Z-Score: {result['max_z_score']:.2f}")
    print(f"Pattern: {result['pattern_summary']}")
    print(f"\nLikely Causes:")
    for cause in result.get("likely_causes", []):
        print(f"  - {cause}")
    print(f"\nRecommended Actions:")
    for action in result.get("recommended_actions", []):
        print(f"  - {action}")
