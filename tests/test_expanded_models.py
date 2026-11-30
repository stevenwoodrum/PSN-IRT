import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import expanded_models as models
from proposed_training import DEFAULT_SETTINGS
from tests.test_proposed_irt import toy_frame
from verify_expanded_data import check_membership, source_content
from verify_expanded_models import verify_fit


class ExpandedModelTests(unittest.TestCase):
    def test_all_families_reload_with_unknown_subjects_and_native_outputs(self):
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        frame = toy_frame(36).assign(cohort="original")
        frame.loc[frame.index >= 24, "normalized_name"] = "never-trained"
        frame.loc[frame.index >= 24, "cohort"] = "added"
        parts = dict(train=frame.iloc[:18], validation=frame.iloc[18:27], heldout=frame.iloc[27:], purged=frame.iloc[:0])
        rng = np.random.default_rng(5814)
        vectors = {i: rng.normal(size=384).astype(np.float32) for i in frame.item_id}
        specs = models.specifications()
        self.assertEqual(len(specs), 15)
        module = models.a1_module()
        with TemporaryDirectory() as temporary, patch.object(module, "MAX_EPOCHS", 2), patch.object(module, "PATIENCE", 1):
            for spec in specs:
                with self.subTest(method=spec["name"]):
                    directory = Path(temporary) / spec["name"]
                    models.run(parts, vectors, directory, {**DEFAULT_SETTINGS, "epochs": 2, "patience": 1},
                               spec, "item_holdout", device)
                    receipt = verify_fit(directory, frame, vectors, parts, spec, "item_holdout", 5814, device)
                    self.assertLess(receipt["max_prediction_error"], 1e-6)
                    saved = directory / "predictions.csv.gz"
                    self.assertTrue(saved.exists())
                    # A saved fit must not audit if its prompt-level identity/label is altered.
                    if spec["name"] == "a1_fnn_brier":
                        import pandas as pd
                        predictions = pd.read_csv(saved, keep_default_na=False)
                        predictions.loc[0, "response"] = 1 - predictions.loc[0, "response"]
                        predictions.to_csv(saved, index=False)
                        with self.assertRaises(AssertionError):
                            verify_fit(directory, frame, vectors, parts, spec, "item_holdout", 5814, device)

    def test_membership_audit_rejects_heldout_benchmark_in_training(self):
        frame = toy_frame(18).assign(cohort="original")
        parts = dict(train=frame.iloc[:6], validation=frame.iloc[6:12], heldout=frame.iloc[12:], purged=frame.iloc[:0])
        with self.assertRaises(AssertionError):
            check_membership(frame, parts, "benchmark__b")

    def test_independent_tau_sanitizer_excludes_hidden_fields(self):
        source = dict(task=dict(user_scenario="public", initial_state="SECRET", description="SECRET"),
                      environment_info=dict(policy="known"), user_guidelines="SECRET")
        self.assertNotIn("SECRET", source_content("tau2_bench", json.dumps(source)))


if __name__ == "__main__":
    unittest.main()
