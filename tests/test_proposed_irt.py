from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from models.proposed_irt import (A_FLOOR, ALL_SUBJECT_FIELDS, CategoricalEncoder, ProposedIRT,
                                 TokenEncoder, item_feature_tokens)
from proposed_training import (DEFAULT_SETTINGS, RECIPES, Recipe, evaluate_fold, load_checkpoint,
                               make_data, predict, run_fold, within_pair_auc)


def toy_frame(n=16):
    rows = []
    for i in range(n):
        rows.append(dict(row_id=i, benchmark_id="b", subject_id="s" + str(i % 3), item_id="i" + str(i),
                         response_id=str(i), item_group="g" + str(i), content="prompt " + str(i),
                         normalized_name="n" + str(i % 3) if i < 12 else "new", provider="p",
                         reasoning_effort="", release_date="2025-01-0" + str(i % 3 + 1), access_date="",
                         harness="h" + str(i % 2), harness_version="", subject_features_extra="x" + str(i % 3),
                         item_features="competition=c%d;problem_idx=%d" % (i % 2, i), response=i % 2))
    return pd.DataFrame(rows)


class ProposedIRTTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_2pl_is_monotone_bounded_and_has_no_c_or_d(self):
        model = ProposedIRT(2, 4).eval()
        self.assertEqual(model.item_param_head[-1].out_features, 2)
        with torch.no_grad():
            model.item_param_head[-1].weight.zero_()
            for logits in ((0., -100.), (3., 100.), (-2., 0.)):
                model.item_param_head[-1].bias.copy_(torch.tensor(logits))
                b, a = model.item_parameters(torch.zeros(1, 4))
                self.assertTrue((a >= A_FLOOR).all())
                theta = torch.linspace(-20, 20, 101)
                p = torch.sigmoid(model.logit(theta, b, a))
                self.assertTrue(torch.isfinite(p).all() and (p.diff() >= 0).all())
                self.assertTrue(((p >= 0) & (p <= 1)).all())
                # 2PL midpoint: theta == b gives exactly 0.5.
                self.assertAlmostEqual(torch.sigmoid(model.logit(b, b, a)).item(), .5, places=6)

    def test_bce_with_logits_matches_probability_bce(self):
        z = torch.tensor([-3., 0., 2.5]); y = torch.tensor([0., 1., 1.])
        torch.testing.assert_close(F.binary_cross_entropy_with_logits(z, y),
                                   F.binary_cross_entropy(torch.sigmoid(z), y))

    def test_item_feature_tokens_and_train_only_vocabulary(self):
        self.assertEqual(item_feature_tokens("competition=aime_2025;problem_idx=2;prompt_source=user_message"),
                         ["competition=aime_2025", "problem_idx=2", "prompt_source=user_message"])
        self.assertEqual(item_feature_tokens("problem_idx=47"), ["problem_idx=30"])
        self.assertEqual(item_feature_tokens(""), [])
        self.assertEqual(item_feature_tokens(None), [])
        encoder = TokenEncoder.fit(["lang=c++", "lang=java", ""])
        vectors = encoder.transform(["lang=rust", "lang=java", ""])
        self.assertEqual(vectors[0].sum(), 0)  # unseen value -> zeros
        self.assertEqual(vectors[1, encoder.lookup["lang=java"]], 1)
        self.assertEqual(vectors[2].sum(), 0)

    def test_subject_encoder_rejects_ids_and_zeroes_unknowns(self):
        with self.assertRaises(ValueError):
            CategoricalEncoder({"subject_id": ["a"]})
        with self.assertRaises(ValueError):
            CategoricalEncoder({"benchmark_id": ["a"]})
        frame = toy_frame()
        encoder = CategoricalEncoder.fit(frame.iloc[:6], ALL_SUBJECT_FIELDS)
        unseen = frame.iloc[[12]].assign(normalized_name="zzz", release_date="2099", harness="new", subject_features_extra="new")
        vector = encoder.transform(unseen)[0]
        # provider, reasoning_effort (""), access_date (""), harness_version ("") remain known.
        self.assertEqual(vector.sum(), 4)

    def test_all_eight_fields_resolve_more_identities_than_a1_fields(self):
        frame = toy_frame()
        a1 = len(frame[["normalized_name", "provider", "reasoning_effort"]].drop_duplicates())
        full = len(frame[list(ALL_SUBJECT_FIELDS)].drop_duplicates())
        self.assertGreaterEqual(full, a1)
        self.assertEqual([r.name for r in RECIPES],
                         ["2pl_a1_fields", "2pl_all_subject_fields", "2pl_item_features", "2pl_full"])

    def test_recipe_input_dimensions(self):
        frame = toy_frame()
        vectors = {i: np.ones(4, dtype=np.float32) for i in frame.item_id}
        for recipe, expected in ((Recipe("t"), 4), (Recipe("f", item_features=True), 4 + 2 + 12)):
            from proposed_training import fit_encoders
            subject, tokens = fit_encoders(frame.iloc[:12], recipe)
            data = make_data(frame, vectors, subject, tokens, recipe, "cpu")
            self.assertEqual(data["items"].shape[1], expected)
            self.assertEqual(len(data["s_idx"]), len(frame))

    def test_within_pair_auc(self):
        frame = pd.DataFrame(dict(benchmark_id=["b"]*4 + ["c"]*2, subject_id=["s"]*4 + ["t"]*2,
                                  response=[0, 1, 0, 1, 1, 1]))
        auc, pairs = within_pair_auc(frame, [.1, .9, .2, .8, .5, .5])
        self.assertEqual((auc, pairs), (1.0, 1))

    def test_training_reload_export_and_outer_withholding(self):
        frame = toy_frame()
        split = dict(train=frame.iloc[:8], validation=frame.iloc[8:12], heldout=frame.iloc[12:], purged=frame.iloc[:0])
        vectors = {item: np.array([1, .5, 0, .2], dtype=np.float32) * (int(item[1:]) % 3) for item in frame.item_id}
        recipe = Recipe("test", ALL_SUBJECT_FIELDS, item_features=True)
        settings = {**DEFAULT_SETTINGS, "epochs": 3, "batch_size": 4}
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "fold"
            run_fold(split, vectors, root, settings, recipe, "test", device="cpu")
            first = pd.read_csv(root / "predictions.csv", keep_default_na=False)
            self.assertNotIn("heldout", set(first.partition))
            model, subject, tokens, saved_recipe, checkpoint = load_checkpoint(root / "best_model.pt")
            self.assertEqual(saved_recipe, recipe)
            # Vocabulary comes from training items only.
            self.assertEqual(tokens.vocabulary, sorted({t for s in split["train"].item_features for t in item_feature_tokens(s)}))
            evaluate_fold(model, subject, tokens, saved_recipe, split, vectors, root, "test", checkpoint["best_epoch"], "cpu")
            saved = pd.read_csv(root / "predictions.csv", keep_default_na=False, dtype={f: str for f in ALL_SUBJECT_FIELDS})
            actual = predict(model, make_data(frame, vectors, subject, tokens, recipe, "cpu"))
            np.testing.assert_allclose(saved.probability, actual, atol=1e-7)
            self.assertEqual((~saved[saved.partition == "heldout"].known_subject).sum(), 4)
            abilities = pd.read_csv(root / "subject_abilities.csv", keep_default_na=False, dtype=str)
            abilities["ability"] = abilities.ability.astype(float)
            params = pd.read_csv(root / "item_parameters.csv", keep_default_na=False).set_index("item_id")
            joined = saved.merge(abilities, on=list(ALL_SUBJECT_FIELDS), validate="many_to_one")
            b, a = params.loc[joined.item_id, "b"].to_numpy(), params.loc[joined.item_id, "a"].to_numpy()
            expected = 1 / (1 + np.exp(-a * (joined.ability.to_numpy() - b)))
            np.testing.assert_allclose(joined.probability, expected, atol=1e-6)
            history = pd.read_csv(root / "training_history.csv")
            self.assertEqual(checkpoint["best_epoch"], int(history.loc[history.validation_equal_pair_Brier.idxmin(), "epoch"]))
            with self.assertRaises(FileExistsError):
                run_fold(split, vectors, root, settings, recipe, "test", device="cpu")
            bad = root / "other.pt"
            torch.save({"model_version": "ordered_metadata_4pl_v1", "state_dict": model.state_dict()}, bad)
            with self.assertRaises(ValueError):
                load_checkpoint(bad)

    def test_4pl_head_matches_stevens_decoding_and_ordered_head_keeps_c_le_d(self):
        torch.manual_seed(0)
        theta = torch.linspace(-6, 6, 25)
        for head in ("4pl", "4pl_ordered"):
            model = ProposedIRT(2, 4, head=head).eval()
            self.assertEqual(model.item_param_head[-1].out_features, 4)
            with torch.no_grad():
                model.item_param_head[-1].weight.zero_()
                for raw in ((0., 0., 0., -3.), (1., 2., 3., -5.), (-1., -2., -1., 4.)):
                    model.item_param_head[-1].bias.copy_(torch.tensor(raw))
                    b, a, c, d = model.item_parameters(torch.zeros(1, 4))
                    z = torch.tensor(raw)
                    torch.testing.assert_close(c, .3 * torch.sigmoid(z[2:3]))
                    expected_d = (torch.sigmoid(z[3:4]) if head == "4pl"
                                  else c + (1 - c) * torch.sigmoid(z[3:4]))
                    torch.testing.assert_close(d, expected_d)
                    p = model.probability(theta, b, a, c, d)
                    torch.testing.assert_close(p, c + (d - c) * torch.sigmoid(a * (theta - b)))
                    self.assertTrue(((p >= 0) & (p <= 1)).all())
                    if head == "4pl_ordered":
                        self.assertTrue((c <= d).all() and (p.diff() >= 0).all())
            with self.assertRaises(ValueError):
                model.logits(torch.zeros(1, 2), torch.zeros(1, 4))
        with self.assertRaises(ValueError):
            ProposedIRT(2, 4, head="3pl")

    def test_4pl_training_reload_export_and_old_2pl_checkpoint_compatibility(self):
        frame = toy_frame()
        split = dict(train=frame.iloc[:8], validation=frame.iloc[8:12], heldout=frame.iloc[12:], purged=frame.iloc[:0])
        vectors = {item: np.array([1, .5, 0, .2], dtype=np.float32) * (int(item[1:]) % 3) for item in frame.item_id}
        settings = {**DEFAULT_SETTINGS, "epochs": 2, "batch_size": 4}
        with TemporaryDirectory() as temporary:
            for head in ("4pl", "4pl_ordered"):
                recipe = Recipe(head, ALL_SUBJECT_FIELDS, item_features=True, head=head)
                root = Path(temporary) / head
                run_fold(split, vectors, root, settings, recipe, "test", device="cpu", score_outer=True)
                model, subject, tokens, saved_recipe, checkpoint = load_checkpoint(root / "best_model.pt")
                self.assertEqual(saved_recipe.head, head)
                saved = pd.read_csv(root / "predictions.csv", keep_default_na=False, dtype={f: str for f in ALL_SUBJECT_FIELDS})
                abilities = pd.read_csv(root / "subject_abilities.csv", keep_default_na=False, dtype=str)
                abilities["ability"] = abilities.ability.astype(float)
                params = pd.read_csv(root / "item_parameters.csv", keep_default_na=False).set_index("item_id")
                joined = saved.merge(abilities, on=list(ALL_SUBJECT_FIELDS), validate="many_to_one")
                b, a, c, d = (params.loc[joined.item_id, f].to_numpy() for f in ("b", "a", "c", "d"))
                expected = c + (d - c) / (1 + np.exp(-a * (joined.ability.to_numpy() - b)))
                np.testing.assert_allclose(joined.probability, expected, atol=1e-6)
            # A checkpoint written before the head option existed still loads as 2PL.
            two = Path(temporary) / "2pl"
            run_fold(split, vectors, two, settings, Recipe("old", ALL_SUBJECT_FIELDS, item_features=True), "test", device="cpu")
            old = torch.load(two / "best_model.pt", weights_only=True)
            old["recipe"].pop("head")
            torch.save(old, two / "legacy_format.pt")
            self.assertEqual(load_checkpoint(two / "legacy_format.pt")[3].head, "2pl")
            mismatched = dict(old, model_version="proposed_4pl_scalar_v1")
            torch.save(mismatched, two / "mismatch.pt")
            with self.assertRaises(ValueError):
                load_checkpoint(two / "mismatch.pt")

    def test_checkpoints_with_removed_mmdocrag_fields(self):
        # The MMDocRAG graded-data options were removed. Checkpoints saved while they existed
        # carry them at defaults and must still load; real MMDocRAG checkpoints must not.
        frame = toy_frame()
        split = dict(train=frame.iloc[:8], validation=frame.iloc[8:12], heldout=frame.iloc[12:], purged=frame.iloc[:0])
        vectors = {item: np.ones(4, dtype=np.float32) for item in frame.item_id}
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "fold"
            run_fold(split, vectors, root, {**DEFAULT_SETTINGS, "epochs": 1, "batch_size": 4},
                     Recipe("r", ALL_SUBJECT_FIELDS, item_features=True), "test", device="cpu")
            saved = torch.load(root / "best_model.pt", weights_only=True)
            for key in ("graded_extra", "graded_weight_share", "graded_head"):
                self.assertNotIn(key, saved["recipe"])
            legacy = dict(saved, recipe={**saved["recipe"], "graded_extra": "", "graded_weight_share": 0.,
                                         "graded_head": False})
            torch.save(legacy, root / "legacy.pt")
            self.assertEqual(load_checkpoint(root / "legacy.pt")[3].name, "r")
            mmdoc = dict(saved, recipe={**saved["recipe"], "graded_extra": "mmdocrag", "graded_weight_share": .2,
                                        "graded_head": False})
            torch.save(mmdoc, root / "mmdoc.pt")
            with self.assertRaises(ValueError):
                load_checkpoint(root / "mmdoc.pt")

    def test_alternative_vector_cache_truncates_renormalizes_and_maps_by_text(self):
        import hashlib, json
        from proposed_training import load_alt_item_vectors
        texts = ["alpha", "beta"]
        full = np.array([[3., 4., 12., 0.], [0., 2., 0., 1.]], dtype=np.float32)
        full /= np.linalg.norm(full, axis=1, keepdims=True)
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "cache.npz"
            np.savez(path, prompt_sha256=np.array([hashlib.sha256(t.encode()).hexdigest() for t in texts]),
                     vectors=full, meta=np.array(json.dumps({"name": "toy"})))
            frame = pd.DataFrame(dict(item_id=["i2", "i1", "i1"], content=["beta", "alpha", "alpha"]))
            vectors, meta = load_alt_item_vectors(path, 2, frame)
            np.testing.assert_allclose(vectors["i1"], [.6, .8], atol=1e-6)  # first 2 dims, re-normalized
            self.assertEqual(meta["name"], "toy")
            np.testing.assert_allclose(vectors["i2"], [0., 1.], atol=1e-6)
            with self.assertRaises(ValueError):
                load_alt_item_vectors(path, 5, frame)
            zero = Path(temporary) / "zero.npz"
            np.savez(zero, prompt_sha256=np.array([hashlib.sha256(b"alpha").hexdigest()]),
                     vectors=np.array([[0., 0., 1.]], dtype=np.float32), meta=np.array("{}"))
            with self.assertRaises(ValueError):  # first 2 dims are all zero
                load_alt_item_vectors(zero, 2, frame.iloc[1:])

    def test_field_and_token_dropout_produce_unseen_value_inputs(self):
        from proposed_training import fit_encoders, input_masks, training_inputs
        frame = toy_frame()
        vectors = {item: np.ones(4, dtype=np.float32) for item in frame.item_id}
        recipe = Recipe("drop", ALL_SUBJECT_FIELDS, item_features=True, field_dropout=1., token_dropout=1.)
        subject, tokens = fit_encoders(frame, recipe)
        data = make_data(frame, vectors, subject, tokens, recipe, "cpu")
        masks = input_masks(subject, tokens, recipe, data["items"].shape[1], "cpu")
        index = torch.arange(len(frame))
        s, i = training_inputs(data, index, recipe, masks)
        self.assertEqual(s.abs().sum().item(), 0)            # every field dropped = all-unseen record
        torch.testing.assert_close(i[:, :4], torch.ones(len(frame), 4))  # text is never dropped
        self.assertEqual(i[:, 4:].abs().sum().item(), 0)     # every token dropped = unknown tokens
        # A dropped field is exactly what the encoder gives an unseen value of that field.
        partial = Recipe("half", ALL_SUBJECT_FIELDS, item_features=True, field_dropout=.5)
        torch.manual_seed(0)
        s, _ = training_inputs(data, index, partial, input_masks(subject, tokens, partial, data["items"].shape[1], "cpu"))
        offsets = np.cumsum([0] + [len(v) for v in subject.categories.values()])
        for row in s.numpy():
            for start, end in zip(offsets[:-1], offsets[1:]):
                self.assertIn(row[start:end].sum(), (0., 1.))  # a whole field is kept or dropped
        self.assertIsNone(input_masks(subject, tokens, Recipe("none", ALL_SUBJECT_FIELDS, item_features=True), 9, "cpu"))

    def test_setup_dropout_hits_setup_fields_only_and_benchmark_weights_balance(self):
        from proposed_training import SETUP_FIELDS, benchmark_weights, fit_encoders, input_masks, training_inputs
        frame = toy_frame()
        vectors = {item: np.ones(4, dtype=np.float32) for item in frame.item_id}
        recipe = Recipe("setup", ALL_SUBJECT_FIELDS, item_features=True, setup_dropout=1.)
        subject, tokens = fit_encoders(frame, recipe)
        data = make_data(frame, vectors, subject, tokens, recipe, "cpu")
        masks = input_masks(subject, tokens, recipe, data["items"].shape[1], "cpu")
        s, _ = training_inputs(data, torch.arange(len(frame)), recipe, masks)
        offsets = np.cumsum([0] + [len(v) for v in subject.categories.values()])
        for field, start, end in zip(subject.categories, offsets[:-1], offsets[1:]):
            dropped = s[:, start:end].abs().sum().item() == 0
            self.assertEqual(dropped, field in SETUP_FIELDS, field)
        frame["benchmark_id"] = np.where(np.arange(len(frame)) < 12, "x", "y")
        w = benchmark_weights(frame)
        self.assertAlmostEqual(w.mean(), 1.)
        totals = pd.Series(w).groupby(frame.benchmark_id).sum()
        self.assertAlmostEqual(totals["x"], totals["y"])

    def test_record_dropout_zeroes_whole_records_and_scale_centering_needs_item_centering(self):
        from proposed_training import fit_encoders, input_masks, training_inputs
        frame = toy_frame()
        vectors = {item: np.ones(4, dtype=np.float32) for item in frame.item_id}
        recipe = Recipe("rec", ALL_SUBJECT_FIELDS, item_features=True, record_dropout=.5)
        subject, tokens = fit_encoders(frame, recipe)
        data = make_data(frame, vectors, subject, tokens, recipe, "cpu")
        torch.manual_seed(1)
        s, _ = training_inputs(data, torch.arange(len(frame)), recipe,
                               input_masks(subject, tokens, recipe, data["items"].shape[1], "cpu"))
        per_row = s.sum(1).numpy()
        self.assertTrue(set(per_row) <= {0., float(len(ALL_SUBJECT_FIELDS))})  # all fields or none
        self.assertTrue((per_row == 0).any() and (per_row > 0).any())
        with TemporaryDirectory() as temporary, self.assertRaises(ValueError):
            split = dict(train=frame.iloc[:8], validation=frame.iloc[8:12], heldout=frame.iloc[12:])
            run_fold(split, vectors, Path(temporary) / "x", DEFAULT_SETTINGS,
                     Recipe("bad", ALL_SUBJECT_FIELDS, center_scale_weight=1.), "t", device="cpu")

    def test_pair_weights_equalize_pairs(self):
        from proposed_training import pair_weights
        frame = toy_frame(14)
        w = pair_weights(frame)
        self.assertAlmostEqual(w.mean(), 1.)
        totals = pd.Series(w).groupby([frame.benchmark_id, frame.subject_id]).sum()
        np.testing.assert_allclose(totals, totals.iloc[0])

    def test_centering_weights_and_penalty_drive_benchmark_means_to_zero(self):
        from proposed_training import centering_weights, fit_encoders, regularizer
        frame = toy_frame()
        frame["benchmark_id"] = np.where(np.arange(len(frame)) < 10, "x", "y")
        codes, unique = pd.factorize(frame.item_id)
        w = centering_weights(frame, codes, len(unique))
        np.testing.assert_allclose(w.sum(1), 1, rtol=1e-6)
        self.assertEqual((w[0] > 0).sum(), 10)  # benchmark x's items only
        recipe = Recipe("c", ALL_SUBJECT_FIELDS, item_features=True, center="item", center_weight=1.)
        subject, tokens = fit_encoders(frame, recipe)
        data = make_data(frame, {i: np.ones(4, dtype=np.float32) * (int(i[1:]) % 3) for i in frame.item_id},
                         subject, tokens, recipe, "cpu")
        data["center_items"] = torch.as_tensor(w)
        torch.manual_seed(0)
        model = ProposedIRT(subject.dimensions, data["items"].shape[1])
        with torch.no_grad():
            model.item_param_head[-1].bias[0] = 3.  # every difficulty shifted far from 0
        start = regularizer(model, data, recipe).item()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        for _ in range(300):
            optimizer.zero_grad(); loss = regularizer(model, data, recipe); loss.backward(); optimizer.step()
        self.assertGreater(start, 1.)
        self.assertLess(loss.item(), 1e-3)
        with self.assertRaises(ValueError):
            with TemporaryDirectory() as temporary:
                split = dict(train=frame.iloc[:8], validation=frame.iloc[8:12], heldout=frame.iloc[12:])
                run_fold(split, {i: np.ones(4, dtype=np.float32) for i in frame.item_id}, Path(temporary) / "x", DEFAULT_SETTINGS,
                         Recipe("bad", ALL_SUBJECT_FIELDS, center="subject"), "t", device="cpu")

    def test_compressed_outputs_hold_the_same_predictions(self):
        from proposed_training import prediction_file
        frame = toy_frame()
        split = dict(train=frame.iloc[:8], validation=frame.iloc[8:12], heldout=frame.iloc[12:], purged=frame.iloc[:0])
        vectors = {item: np.array([1, .5, 0, .2], dtype=np.float32) * (int(item[1:]) % 3) for item in frame.item_id}
        recipe = Recipe("gz", ALL_SUBJECT_FIELDS, item_features=True)
        settings = {**DEFAULT_SETTINGS, "epochs": 2, "batch_size": 4}
        with TemporaryDirectory() as temporary:
            plain, packed = Path(temporary) / "plain", Path(temporary) / "packed"
            run_fold(split, vectors, plain, settings, recipe, "t", device="cpu", score_outer=True)
            run_fold(split, vectors, packed, settings, recipe, "t", device="cpu", score_outer=True, compress=True)
            self.assertEqual(prediction_file(plain).name, "predictions.csv")
            self.assertEqual(prediction_file(packed).name, "predictions.csv.gz")
            self.assertTrue((packed / "split.csv.gz").exists() and not (packed / "split.csv").exists())
            pd.testing.assert_frame_equal(pd.read_csv(prediction_file(plain)), pd.read_csv(prediction_file(packed)))
            with self.assertRaises(FileNotFoundError):
                prediction_file(Path(temporary))

    def test_lobo_recipes_train_reload_and_reconstruct(self):
        from proposed_training import LOBO_RECIPES
        frame = toy_frame()
        split = dict(train=frame.iloc[:8], validation=frame.iloc[8:12], heldout=frame.iloc[12:], purged=frame.iloc[:0])
        vectors = {item: np.array([1, .5, 0, .2], dtype=np.float32) * (int(item[1:]) % 3) for item in frame.item_id}
        settings = {**DEFAULT_SETTINGS, "epochs": 2, "batch_size": 4}
        with TemporaryDirectory() as temporary:
            for recipe in LOBO_RECIPES:
                root = Path(temporary) / recipe.name
                run_fold(split, vectors, root, settings, recipe, "test", device="cpu", score_outer=True)
                model, subject, tokens, saved, _ = load_checkpoint(root / "best_model.pt")
                self.assertEqual(saved, recipe)
                saved_p = pd.read_csv(root / "predictions.csv", keep_default_na=False).probability
                # Dropout is training-only: inference is deterministic and matches the saved scores.
                rows = pd.concat([split[k] for k in ("train", "validation", "heldout")])
                np.testing.assert_allclose(saved_p, predict(model, make_data(rows, vectors, subject, tokens, recipe, "cpu")), atol=1e-7)

    def test_release_year_and_name_tokens(self):
        from models.proposed_irt import release_year, subject_name_tokens
        self.assertAlmostEqual(release_year("2025-01-01"), 2025.)
        self.assertAlmostEqual(release_year("2023-09"), 2023 + 8 / 12 + 14 / 365)
        self.assertAlmostEqual(release_year("2024"), 2024.5)
        for bad in ("", "soon", "2025-13-01", "25-01-01", None):
            self.assertTrue(np.isnan(release_year(bad)), bad)
        self.assertEqual(subject_name_tokens("Google Gemini 2.5 Pro", ""), ["2.5", "gemini", "google", "pro"])
        # A blank name is still described by the values in subject_features_extra; keys are not tokens.
        self.assertEqual(subject_name_tokens("", "model_config=xai/grok-3-mini-low;source_model_name=Grok 3 Mini (low)"),
                         ["3", "grok", "low", "mini", "xai"])
        self.assertEqual(subject_name_tokens("", "no_pairs_here"), [])

    def test_structured_subject_features_are_train_only_and_unseen_values_keep_signal(self):
        from proposed_training import fit_encoders, input_masks, training_inputs
        frame = toy_frame()
        frame["normalized_name"] = ["Acme Alpha 1", "Acme Alpha 2", "Beta Pro", ""] * 4
        frame["subject_features_extra"] = ["", "", "", "model_config=acme/gamma-mini"] * 4
        frame["release_date"] = ["2024-01-01", "2025-01-01", "", "2026-01-01"] * 4
        train = frame.iloc[:3]                                   # the blank-name record is not in training
        plain = CategoricalEncoder.fit(train, ALL_SUBJECT_FIELDS)
        recipe = Recipe("s", ALL_SUBJECT_FIELDS, item_features=True, subject_structured=("date", "name_tokens"))
        encoder, tokens = fit_encoders(train, recipe)
        # Defaults are unchanged: same one-hot columns first, structured columns appended.
        self.assertEqual(plain.structured_state(), {})
        self.assertEqual(plain.groups, list(ALL_SUBJECT_FIELDS))
        self.assertEqual(encoder.name_vocabulary, ["1", "2", "acme", "alpha", "beta", "pro"])
        self.assertAlmostEqual(encoder.date["mean"], 2024.5)
        self.assertAlmostEqual(encoder.date["std"], .5)
        self.assertEqual(encoder.dimensions, plain.dimensions + 2 + 6)
        self.assertEqual(encoder.groups, list(ALL_SUBJECT_FIELDS) + ["release_date#numeric", "name#tokens"])
        x = encoder.transform(frame.iloc[:4])
        np.testing.assert_array_equal(x[:, :plain.dimensions], plain.transform(frame.iloc[:4]))
        extra = x[:, plain.dimensions:]
        np.testing.assert_allclose(extra[0], [-1, 1, 1, 0, 1, 1, 0, 0])
        np.testing.assert_allclose(extra[2], [0, 0, 0, 0, 0, 0, 1, 1])  # missing date -> (0, 0)
        # Unseen record: its name/extra/date one-hots are zeros, but the shared "acme" token and
        # the (clipped) numeric date still describe it.
        for field in ("normalized_name", "subject_features_extra", "release_date"):
            columns = list(encoder.lookup[field].values())
            self.assertEqual(x[3, columns].sum(), 0)
        np.testing.assert_allclose(extra[3], [3, 1, 0, 0, 1, 0, 0, 0])
        # A reloaded encoder gives identical vectors.
        again = CategoricalEncoder(encoder.categories, **encoder.structured_state())
        np.testing.assert_array_equal(again.transform(frame), encoder.transform(frame))
        with self.assertRaises(ValueError):
            CategoricalEncoder.fit(train, ("provider",), ("date",))      # source fields missing
        with self.assertRaises(ValueError):
            CategoricalEncoder.fit(train, ALL_SUBJECT_FIELDS, ("embedding",))
        # Dropout groups: field dropout removes structured features too; identity dropout removes
        # only the whole-name one-hots and keeps tokens and date.
        vectors = {item: np.ones(4, dtype=np.float32) for item in frame.item_id}
        data = make_data(frame.iloc[:3], vectors, encoder, tokens, recipe, "cpu")
        index = torch.arange(3)
        everything = Recipe("all", ALL_SUBJECT_FIELDS, item_features=True, field_dropout=1.,
                            subject_structured=recipe.subject_structured)
        s, _ = training_inputs(data, index, everything, input_masks(encoder, tokens, everything, data["items"].shape[1], "cpu"))
        self.assertEqual(s.abs().sum().item(), 0)
        identity = Recipe("id", ALL_SUBJECT_FIELDS, item_features=True, identity_dropout=1.,
                          subject_structured=recipe.subject_structured)
        s, _ = training_inputs(data, index, identity, input_masks(encoder, tokens, identity, data["items"].shape[1], "cpu"))
        kept = data["subjects"]
        for group, name in enumerate(encoder.groups):
            columns = np.flatnonzero(encoder.group_of_column == group)
            if name in ("normalized_name", "subject_features_extra"):
                self.assertEqual(s[:, columns].abs().sum().item(), 0, name)
            else:
                torch.testing.assert_close(s[:, columns], kept[:, columns])

    def test_structured_recipe_trains_reloads_and_old_checkpoints_still_load(self):
        frame = toy_frame()
        split = dict(train=frame.iloc[:8], validation=frame.iloc[8:12], heldout=frame.iloc[12:], purged=frame.iloc[:0])
        vectors = {item: np.array([1, .5, 0, .2], dtype=np.float32) * (int(item[1:]) % 3) for item in frame.item_id}
        settings = {**DEFAULT_SETTINGS, "epochs": 2, "batch_size": 4}
        recipe = Recipe("s", ALL_SUBJECT_FIELDS, item_features=True, field_dropout=.2, identity_dropout=.5,
                        subject_structured=("date", "name_tokens"))
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "fold"
            run_fold(split, vectors, root, settings, recipe, "test", device="cpu", score_outer=True)
            model, subject, tokens, saved, checkpoint = load_checkpoint(root / "best_model.pt")
            self.assertEqual(saved, recipe)
            self.assertEqual(set(checkpoint["subject_structured"]), {"date", "name_vocabulary"})
            self.assertEqual(model.student_net[0].in_features, subject.dimensions)
            rows = pd.concat([split[k] for k in ("train", "validation", "heldout")])
            saved_p = pd.read_csv(root / "predictions.csv", keep_default_na=False).probability
            np.testing.assert_allclose(saved_p, predict(model, make_data(rows, vectors, subject, tokens, recipe, "cpu")), atol=1e-7)
            # A checkpoint written before these options existed (no keys for them) loads as before.
            plain = Path(temporary) / "plain"
            run_fold(split, vectors, plain, settings, Recipe("p", ALL_SUBJECT_FIELDS, item_features=True), "test", device="cpu")
            old = torch.load(plain / "best_model.pt", weights_only=True)
            del old["subject_structured"], old["recipe"]["subject_structured"], old["recipe"]["identity_dropout"]
            torch.save(old, plain / "old.pt")
            _, old_subject, _, old_recipe, _ = load_checkpoint(plain / "old.pt")
            self.assertEqual(old_recipe.subject_structured, ())
            self.assertEqual(old_subject.dimensions, old_subject.categorical_dimensions)

    def test_relative_tower_routes_columns_and_leaves_default_models_unchanged(self):
        torch.manual_seed(3)
        plain = ProposedIRT(6, 4)
        torch.manual_seed(3)
        towered = ProposedIRT(6, 4, relative_tower=True)
        # Created last: the shared layers start from exactly the same weights, and a default model
        # has no extra parameters or buffers.
        self.assertFalse(any("relative" in k or "context" in k for k in plain.state_dict()))
        for key, value in plain.state_dict().items():
            torch.testing.assert_close(towered.state_dict()[key], value)
        towered.set_relative_columns([4, 5])
        towered.eval()
        x = torch.rand(5, 6)
        changed = x.clone(); changed[:, 4:] += 1.
        with torch.no_grad():
            torch.testing.assert_close(towered.ability(x), towered.student_net(x * towered.context_mask).flatten()
                                       + towered.relative_ability(x))
            # Relative columns reach only the relative tower; context columns only the main tower.
            torch.testing.assert_close(towered.student_net(x * towered.context_mask),
                                       towered.student_net(changed * towered.context_mask))
            self.assertFalse(torch.allclose(towered.relative_ability(x), towered.relative_ability(changed)))
            other = x.clone(); other[:, :4] += 1.
            torch.testing.assert_close(towered.relative_ability(x), towered.relative_ability(other))
        with self.assertRaises(ValueError):
            towered.set_relative_columns([])
        reloaded = ProposedIRT(6, 4, relative_tower=True)
        reloaded.load_state_dict(towered.state_dict())
        torch.testing.assert_close(reloaded.relative_mask, towered.relative_mask)

    def test_sqrt_pair_weights_and_unseen_subject_validation_view(self):
        from proposed_training import pair_weights, sqrt_pair_weights
        frame = toy_frame()
        frame["subject_id"] = ["a"] * 9 + ["b"] * 4 + ["c"] * 3
        w = sqrt_pair_weights(frame)
        self.assertAlmostEqual(w.mean(), 1.)
        totals = pd.Series(w).groupby(frame.subject_id).sum()
        self.assertAlmostEqual(totals["a"] / totals["b"], 3 / 2)        # sqrt(9) / sqrt(4)
        equal = pd.Series(pair_weights(frame)).groupby(frame.subject_id).sum()
        self.assertAlmostEqual(equal["a"], equal["b"])
        frame = toy_frame()
        split = dict(train=frame.iloc[:8], validation=frame.iloc[8:12], heldout=frame.iloc[12:], purged=frame.iloc[:0])
        vectors = {item: np.array([1, .5, 0, .2], dtype=np.float32) * (int(item[1:]) % 3) for item in frame.item_id}
        settings = {**DEFAULT_SETTINGS, "epochs": 4, "batch_size": 4}
        recipe = Recipe("vu", ALL_SUBJECT_FIELDS, item_features=True, validation_view="unseen_subject",
                        subject_structured=("date", "name_tokens"))
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "fold"
            run_fold(split, vectors, root, settings, recipe, "test", device="cpu", score_outer=True)
            history = pd.read_csv(root / "training_history.csv")
            _, _, _, _, checkpoint = load_checkpoint(root / "best_model.pt")
            self.assertEqual(checkpoint["best_epoch"], int(history.loc[history.validation_monitored.idxmin(), "epoch"]))
            self.assertFalse(np.allclose(history.validation_monitored, history.validation_equal_pair_Brier))
            plain = Path(temporary) / "plain"
            run_fold(split, vectors, plain, settings, Recipe("p", ALL_SUBJECT_FIELDS, item_features=True), "test", device="cpu")
            history = pd.read_csv(plain / "training_history.csv")
            np.testing.assert_array_equal(history.validation_monitored, history.validation_equal_pair_Brier)
            with self.assertRaises(ValueError):
                run_fold(split, vectors, Path(temporary) / "bad", settings,
                         Recipe("bad", ALL_SUBJECT_FIELDS, validation_view="other"), "t", device="cpu")

    def test_weight_averaging_checkpoints_the_averaged_weights(self):
        frame = toy_frame()
        split = dict(train=frame.iloc[:8], validation=frame.iloc[8:12], heldout=frame.iloc[12:], purged=frame.iloc[:0])
        vectors = {item: np.array([1, .5, 0, .2], dtype=np.float32) * (int(item[1:]) % 3) for item in frame.item_id}
        settings = {**DEFAULT_SETTINGS, "epochs": 3, "batch_size": 4}
        with TemporaryDirectory() as temporary:
            states = {}
            for name, decay in (("plain", 0.), ("ema", .9)):
                root = Path(temporary) / name
                recipe = Recipe(name, ALL_SUBJECT_FIELDS, item_features=True, ema_decay=decay)
                run_fold(split, vectors, root, settings, recipe, "test", device="cpu", score_outer=True)
                model, subject, tokens, saved, checkpoint = load_checkpoint(root / "best_model.pt")
                self.assertEqual(saved, recipe)
                states[name] = (checkpoint, pd.read_csv(root / "training_history.csv"))
                rows = pd.concat([split[k] for k in ("train", "validation", "heldout")])
                saved_p = pd.read_csv(root / "predictions.csv", keep_default_na=False).probability
                np.testing.assert_allclose(saved_p, predict(model, make_data(rows, vectors, subject, tokens, recipe, "cpu")), atol=1e-7)
            # Same seed and data: the live weights follow the same path, but the scored and saved
            # weights are the averaged ones, so the histories and checkpoints differ.
            self.assertFalse(np.allclose(states["plain"][1].validation_row_Brier, states["ema"][1].validation_row_Brier))
            with self.assertRaises(ValueError):
                run_fold(split, vectors, Path(temporary) / "bad", settings,
                         Recipe("bad", ALL_SUBJECT_FIELDS, ema_decay=1.), "t", device="cpu")


if __name__ == "__main__":
    unittest.main()
