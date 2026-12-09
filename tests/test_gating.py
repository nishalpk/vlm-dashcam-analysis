"""Offline unit tests for the three-pass evidence gate."""

import unittest

from src.phase3.gating import gate_three_passes


class GateThreePassesTests(unittest.TestCase):
    def test_drops_single_pass_vehicle_and_timeline_claims(self):
        shared_timeline = [
            "A sedan enters the junction before impact.",
        ]
        passes = [
            {
                "vehicles": ["sedan", "SUV"],
                "fault_analysis": "The sedan appears to enter the junction first.",
                "conditions": {"road": "urban road", "weather": "clear", "visibility": "good"},
                "severity": "moderate",
                "timeline": shared_timeline,
                "confidence_flag": False,
            },
            {
                "vehicles": ["Sedan"],
                "fault_analysis": "The sedan enters the junction before the crash.",
                "conditions": {"road": "Urban Road", "weather": "clear", "visibility": "good"},
                "severity": "moderate",
                "timeline": ["A sedan enters the junction before the crash."],
                "confidence_flag": False,
            },
            {
                "vehicles": ["sedan", "helicopter"],
                "fault_analysis": "The sedan enters the junction before the collision.",
                "conditions": {"road": "urban road", "weather": "clear", "visibility": "good"},
                "severity": "severe",
                "timeline": [
                    "A sedan enters the junction before the collision.",
                    "A red helicopter lands beside the road.",
                ],
                "confidence_flag": False,
            },
        ]

        gated = gate_three_passes(*passes)

        self.assertEqual(gated["vehicles"], ["sedan"])
        self.assertEqual(gated["severity"], "moderate")
        self.assertEqual(gated["conditions"]["road"], "urban road")
        self.assertEqual(len(gated["timeline"]), 1)
        self.assertTrue(gated["gating_enabled"])
        self.assertEqual(gated["gating_passes"], 3)

        flagged = gated["flagged_claims"]
        self.assertTrue(any(item["type"] == "vehicle" and item["claim"] == "SUV" for item in flagged))
        self.assertTrue(any(
            item["type"] == "vehicle" and item["claim"] == "helicopter"
            for item in flagged
        ))
        self.assertTrue(any(
            item["type"] == "timeline" and "helicopter" in item["claim"]
            for item in flagged
        ))

    def test_all_distinct_severities_use_median_and_no_incident_vote(self):
        passes = [
            {
                "vehicles": [],
                "fault_analysis": "No collision or incident occurred in this clip.",
                "conditions": {"road": "road", "weather": "clear", "visibility": "good"},
                "severity": "minor",
                "timeline": [],
                "confidence_flag": False,
            },
            {
                "vehicles": [],
                "fault_analysis": "The frames show a traffic incident.",
                "conditions": {"road": "road", "weather": "clear", "visibility": "good"},
                "severity": "moderate",
                "timeline": [],
                "confidence_flag": False,
            },
            {
                "vehicles": [],
                "fault_analysis": "No incident happened during the clip.",
                "conditions": {"road": "road", "weather": "clear", "visibility": "good"},
                "severity": "severe",
                "timeline": [],
                "confidence_flag": False,
            },
        ]

        gated = gate_three_passes(*passes)

        self.assertEqual(gated["severity"], "none")
        self.assertEqual(gated["fault_analysis"], passes[1]["fault_analysis"])
        self.assertTrue(gated["confidence_flag"])


if __name__ == "__main__":
    unittest.main()
