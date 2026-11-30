from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import torch

import run_expanded_ema_4pl as ema4pl
from proposed_training import DEFAULT_SETTINGS, Recipe, load_checkpoint, make_data, predict, run_fold
from test_proposed_irt import toy_frame


class EmaFourPLTests(unittest.TestCase):
    def test_only_the_head_changes_from_the_best_method(self):
        specs = ema4pl.specifications()
        self.assertEqual([s["recipe"]["head"] for s in specs], ["4pl_ordered", "4pl"])
        self.assertEqual([s["name"] for s in specs], ["4pl_ordered_lobo_bc30_sfeat_id5_sqrtw_ema",
                                                      "4pl_lobo_bc30_sfeat_id5_sqrtw_ema"])
        for spec in specs:
            self.assertEqual(spec["recipe"]["ema_decay"], .997)
            self.assertEqual(spec["recipe"]["subject_structured"], ("date", "name_tokens"))

    def test_both_heads_train_with_ema_reload_and_keep_bounds(self):
        torch.set_num_threads(2)
        frame = toy_frame()
        split = dict(train=frame.iloc[:8], validation=frame.iloc[8:12], heldout=frame.iloc[12:], purged=frame.iloc[:0])
        vectors = {item: np.array([1, .5, 0, .2], dtype=np.float32) * (int(item[1:]) % 3) for item in frame.item_id}
        settings = {**DEFAULT_SETTINGS, "epochs": 2, "batch_size": 4}
        with TemporaryDirectory() as temporary:
            for spec in ema4pl.specifications():
                recipe = Recipe(**spec["recipe"])
                root = Path(temporary) / spec["name"]
                run_fold(split, vectors, root, settings, recipe, "test", device="cpu", score_outer=True)
                model, subject, tokens, saved, _ = load_checkpoint(root / "best_model.pt")
                self.assertEqual(saved, recipe)
                rows = pd.concat([split[k] for k in ("train", "validation", "heldout")])
                saved_p = pd.read_csv(root / "predictions.csv", keep_default_na=False).probability
                np.testing.assert_allclose(saved_p, predict(model, make_data(rows, vectors, subject, tokens, recipe, "cpu")),
                                           atol=1e-7)
                params = pd.read_csv(root / "item_parameters.csv", keep_default_na=False)
                self.assertTrue(((params.c >= 0) & (params.c <= .3) & (params.d <= 1)).all())
                if recipe.head == "4pl_ordered":
                    self.assertTrue((params.d >= params.c).all())


if __name__ == "__main__":
    unittest.main()
