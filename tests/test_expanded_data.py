import json
import unittest

import pandas as pd

from expanded_data import assign_groups, filtered_features, issue_key, split_groups, task_content


class ExpandedDataTests(unittest.TestCase):
    def test_issue_identity_matches_across_tracks_and_case(self):
        self.assertEqual(issue_key("python/Org__Repo-Name-123"), issue_key("org__repo-name-123"))
        self.assertEqual(issue_key("aime_2025::2"), "")

    def test_tau_input_excludes_author_answers_and_hidden_state(self):
        source = dict(task=dict(user_scenario={"instructions": "request"}, ticket=None,
                                description={"purpose": "SECRET"}, initial_state="HIDDEN"),
                      environment_info={"policy": "public"}, user_guidelines="SIMULATOR")
        content = task_content("tau2_bench", json.dumps(source))
        self.assertNotIn("SECRET", content)
        self.assertNotIn("HIDDEN", content)
        self.assertNotIn("SIMULATOR", content)
        self.assertLess(content.index("request"), content.index("public"))

    def test_feature_allowlist_excludes_identifiers_and_grades(self):
        self.assertEqual(filtered_features("repo=a/b;response=1;source_id=123;track=python", {"repo", "track"}),
                         "repo=a/b;track=python")

    def test_grouping_is_transitive_and_split_keeps_groups_together(self):
        items = pd.DataFrame(dict(item_id=["a", "b", "c", "d", "e", "f"],
                                  content=["same text", "same  text", "different", "d", "e", "f"],
                                  issue_key=["", "r#1", "r#1", "", "", ""]))
        groups = assign_groups(items)
        self.assertEqual(groups["a"], groups["c"])
        frame = items.assign(item_group=items.item_id.map(groups))
        split = split_groups(frame, 5814)
        self.assertEqual(sum(map(len, split.values())), len(items))
        self.assertTrue(set(split["train"].item_group).isdisjoint(split["validation"].item_group))


if __name__ == "__main__":
    unittest.main()
