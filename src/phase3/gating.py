"""Consensus gating for three independent VLM incident analyses."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any


_CONTENT_WORDS = re.compile(r"[a-z0-9]+")
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "before", "by", "during", "for",
    "from", "in", "into", "is", "it", "of", "on", "or", "over", "the",
    "then", "to", "was", "were", "with",
}
_SEVERITY_RANK = {"none": 0, "minor": 1, "moderate": 2, "severe": 3}


def _normalized(value: Any) -> str:
    return " ".join(str(value or "").casefold().split())


def _content_words(value: str) -> set[str]:
    return {
        word for word in _CONTENT_WORDS.findall(value.casefold())
        if word not in _STOP_WORDS
    }


def _jaccard_similarity(left: str, right: str) -> float:
    left_words = _content_words(left)
    right_words = _content_words(right)
    if not left_words or not right_words:
        return 0.0
    return len(left_words & right_words) / len(left_words | right_words)


def _mentions_no_incident(value: Any) -> bool:
    text = _normalized(value)
    patterns = (
        r"\bno\s+(?:vehicle\s+)?(?:collision|crash|incident|impact|accident)\b",
        r"\b(?:collision|crash|incident|impact|accident)\s+(?:did not|didn't|never)\s+(?:occur|happen|take place)\b",
        r"\bno\s+(?:collision|crash|incident|impact|accident)\s+(?:occurred|happened|took place)\b",
    )
    return any(re.search(pattern, text) for pattern in patterns)


def _timeline_consensus(passes: tuple[dict[str, Any], ...]) -> tuple[list[str], list[dict[str, Any]]]:
    mentions: list[tuple[int, str]] = []
    for pass_index, result in enumerate(passes, start=1):
        timeline = result.get("timeline", [])
        if isinstance(timeline, str):
            timeline = [timeline]
        if not isinstance(timeline, list):
            continue
        for bullet in timeline:
            text = str(bullet or "").strip()
            if text:
                mentions.append((pass_index, text))

    parents = list(range(len(mentions)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parents[root_right] = root_left

    for left in range(len(mentions)):
        for right in range(left + 1, len(mentions)):
            if mentions[left][0] != mentions[right][0] and _jaccard_similarity(
                mentions[left][1], mentions[right][1]
            ) >= 0.40:
                union(left, right)

    clusters: dict[int, list[tuple[int, str]]] = {}
    for index, mention in enumerate(mentions):
        clusters.setdefault(find(index), []).append(mention)

    timeline_consensus: list[str] = []
    flagged_claims: list[dict[str, Any]] = []
    for cluster in clusters.values():
        source_passes = sorted({pass_index for pass_index, _ in cluster})
        representative = min(
            (text for _, text in cluster),
            key=lambda text: (len(text), text.casefold()),
        )
        if len(source_passes) >= 2:
            timeline_consensus.append(representative)
        else:
            flagged_claims.append({
                "type": "timeline",
                "claim": representative,
                "passes": source_passes,
            })

    return timeline_consensus, flagged_claims


def gate_three_passes(
    pass1: dict[str, Any],
    pass2: dict[str, Any],
    pass3: dict[str, Any],
) -> dict[str, Any]:
    """Return only facts supported by at least two independent VLM passes."""
    passes = (pass1 or {}, pass2 or {}, pass3 or {})
    flagged_claims: list[dict[str, Any]] = []

    vehicle_counts: Counter[str] = Counter()
    vehicle_display: dict[str, str] = {}
    vehicle_sources: dict[str, list[int]] = {}
    for pass_index, result in enumerate(passes, start=1):
        vehicles = result.get("vehicles", [])
        if isinstance(vehicles, str):
            vehicles = [vehicles]
        if not isinstance(vehicles, list):
            continue
        seen_in_pass: set[str] = set()
        for vehicle in vehicles:
            display = str(vehicle or "").strip()
            normalized = _normalized(display)
            if not normalized or normalized in seen_in_pass:
                continue
            seen_in_pass.add(normalized)
            vehicle_display.setdefault(normalized, display)
            vehicle_sources.setdefault(normalized, []).append(pass_index)
    for normalized, source_passes in vehicle_sources.items():
        if len(source_passes) >= 2:
            vehicle_counts[normalized] = len(source_passes)
        else:
            flagged_claims.append({
                "type": "vehicle",
                "claim": vehicle_display[normalized],
                "passes": source_passes,
            })

    conditions: dict[str, str] = {}
    for field in ("road", "weather", "visibility"):
        values: list[str] = []
        for result in passes:
            pass_conditions = result.get("conditions")
            value = pass_conditions.get(field) if isinstance(pass_conditions, dict) else None
            values.append(str(value or "unknown").strip())
        normalized_values = [_normalized(value) for value in values]
        counts = Counter(normalized_values)
        majority = next((value for value, count in counts.items() if count >= 2), None)
        if majority is not None:
            conditions[field] = values[normalized_values.index(majority)]
        else:
            conditions[field] = "unknown"
            flagged_claims.append({
                "type": "condition",
                "field": field,
                "claims": values,
            })

    severities = [
        _normalized(result.get("severity")) or "unknown"
        for result in passes
    ]
    severity_counts = Counter(severities)
    majority_severity = next(
        (severity for severity, count in severity_counts.items() if count >= 2),
        None,
    )
    all_severities_differ = len(set(severities)) == 3
    if majority_severity is not None:
        severity = majority_severity
    else:
        ranked = sorted(
            enumerate(severities),
            key=lambda item: (_SEVERITY_RANK.get(item[1], 2), item[0]),
        )
        severity = ranked[1][1]

    selected_pass_index = next(
        (index for index, item in enumerate(severities) if item == severity),
        0,
    )
    fault_analysis = str(passes[selected_pass_index].get("fault_analysis") or "")
    if sum(_mentions_no_incident(result.get("fault_analysis")) for result in passes) >= 2:
        severity = "none"

    confidence_votes = [
        value if isinstance(value := result.get("confidence_flag", False), bool)
        else _normalized(value) in {"true", "yes", "1"}
        for result in passes
    ]
    confidence_flag = sum(confidence_votes) >= 2 or all_severities_differ

    timeline, timeline_flags = _timeline_consensus(passes)
    flagged_claims.extend(timeline_flags)

    return {
        "vehicles": [
            vehicle_display[key]
            for key, count in vehicle_counts.items()
            if count >= 2
        ],
        "fault_analysis": fault_analysis,
        "conditions": conditions,
        "severity": severity,
        "timeline": timeline,
        "confidence_flag": confidence_flag,
        "gating_enabled": True,
        "gating_passes": 3,
        "flagged_claims": flagged_claims,
    }
