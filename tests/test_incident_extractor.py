"""Offline tests for incident-window merge and duration filtering."""

import unittest

from src.phase2.incident_windows import IncidentWindow, merge_incident_windows


class IncidentWindowMergeTests(unittest.TestCase):
    def test_merges_close_windows_and_discards_subsecond_fragment(self):
        windows = [
            IncidentWindow(trigger_frame=20, fps=10, before_s=1, after_s=1),
            IncidentWindow(trigger_frame=35, fps=10, before_s=1, after_s=1),
            IncidentWindow(trigger_frame=65, fps=10, before_s=1, after_s=1),
            IncidentWindow(trigger_frame=112, fps=10, before_s=0.2, after_s=0.2),
        ]

        merged = merge_incident_windows(windows)

        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].metadata["start_sec"], 1.0)
        self.assertEqual(merged[0].metadata["end_sec"], 7.5)
        self.assertEqual(merged[0].metadata["duration_sec"], 6.5)
        self.assertEqual(merged[0].trigger_frames, [20, 35, 65])

    def test_gap_of_exactly_three_seconds_stays_separate(self):
        windows = [
            IncidentWindow(trigger_frame=10, fps=10, before_s=1, after_s=1),
            IncidentWindow(trigger_frame=60, fps=10, before_s=1, after_s=1),
        ]

        merged = merge_incident_windows(windows)

        self.assertEqual(len(merged), 2)


if __name__ == "__main__":
    unittest.main()
