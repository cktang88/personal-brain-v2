"""Offline checks of the simulator plumbing. No network: the model call is stubbed."""

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from brain import llm


def fake_post(payload, retries=0):
    """Answer every target with its stated average plus 0.25, and count calls."""
    fake_post.calls += 1
    user = payload["messages"][1]["content"]
    found = re.findall(r"^(t\d+): .*\(average (\d\.\d+)\)", user, flags=re.M)
    text = json.dumps({k: round(float(v) + 0.25, 2) for k, v in found})
    return {"choices": [{"message": {"content": text}}], "usage": {"cost": 0.0}}


fake_post.calls = 0


class SimulatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patches = [mock.patch.object(llm, "RESPONSES", Path(self.tmp.name)),
                        mock.patch.object(llm, "_post", fake_post)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def test_parse_tolerates_noise_and_clips(self):
        out = llm.parse('Sure! {"t1": 3.4, "t3": 7, t2: 0.2}', 4)
        np.testing.assert_allclose(out[:3], [3.4, 1.0, 5.0])
        self.assertTrue(np.isnan(out[3]))

    def test_simulate_uses_prior_and_cache(self):
        questions = [("I like tea.", "traits"), ("I support taxes.", "policy")]
        targets = [("I value honesty.", "values"), ("I enjoy jazz.", "music")]
        prior = np.array([4.1, 2.6])
        hist = np.array([[5, np.nan], [1, 2]])
        fake_post.calls = 0
        a = llm.simulate("stub/model", questions, hist, targets, prior, workers=1)
        np.testing.assert_allclose(a, np.tile(prior + 0.25, (2, 1)))
        b = llm.simulate("stub/model", questions, hist, targets, prior, workers=1)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(fake_post.calls, 2)  # second pass served from the cache

    def test_prompt_never_contains_target_answers(self):
        prompt = llm.persona_prompt([("Q", "traits")], [3.0], [("T", "values")], [3.5])
        self.assertIn("skipped", llm.persona_prompt([("Q", "traits")], [np.nan],
                                                    [("T", "values")], [3.5]))
        self.assertEqual(prompt.count("average"), 2)  # header + one target, no labels


if __name__ == "__main__":
    unittest.main()
