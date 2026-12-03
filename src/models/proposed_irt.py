"""Proposal Approach 2 (scalar-ability variant): metadata/text-conditioned 2PL IRT.

P(correct) = sigmoid(a_i * (theta_s - b_i)), with scalar theta_s from a subject
network and (a_i, b_i) from an item network. The 4PL guessing (c) and
feasibility (d) parameters are omitted, as in Proposal_Team_5 Section III.
a_i = softplus(z_a) + A_FLOOR > 0, so probability is strictly increasing in
theta. Optional 4PL heads (same inputs) test keeping c and d:
P = c + (d - c) * sigmoid(a_i (theta_s - b_i)), c = 0.3*sigmoid, and d either
sigmoid (Steven's decoding) or c + (1 - c)*sigmoid (ordered). Legacy
Semantic_IRT and ordered_metadata_4pl_v1 checkpoints are not accepted by this
module's loader and keep their own meaning.
"""

import re

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


MODEL_VERSION = "proposed_2pl_scalar_v1"
# Output-formula variants. "4pl" decodes exactly like Steven's Semantic_IRT
# (independent d, so d < c is possible); "4pl_ordered" guarantees c <= d.
MODEL_VERSIONS = {"2pl": MODEL_VERSION, "4pl": "proposed_4pl_scalar_v1",
                  "4pl_ordered": "proposed_4pl_ordered_scalar_v1"}
HEAD_OUTPUTS = {"2pl": 2, "4pl": 4, "4pl_ordered": 4}
A1_SUBJECT_FIELDS = ("normalized_name", "provider", "reasoning_effort")
ALL_SUBJECT_FIELDS = A1_SUBJECT_FIELDS + (
    "release_date", "access_date", "harness", "harness_version", "subject_features_extra")
A_FLOOR = 0.1
PROBLEM_INDEX_CAP = 30


STRUCTURED_SUBJECT_FEATURES = ("date", "name_tokens")
# Fields the structured features are computed from; a recipe using them must include these.
STRUCTURED_SOURCE_FIELDS = ("normalized_name", "release_date", "subject_features_extra")
DATE_CLIP = 3.


def release_year(text):
    """'YYYY', 'YYYY-MM' or 'YYYY-MM-DD' -> fractional year; anything else -> NaN (missing)."""
    match = re.fullmatch(r"(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?", text.strip()) if isinstance(text, str) else None
    if not match:
        return float("nan")
    year, month, day = match.groups()
    month, day = (int(month), int(day or 15)) if month else (7, 1)
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return float("nan")
    return int(year) + (month - 1) / 12 + (day - 1) / 365


def subject_name_tokens(name, extra):
    """Lower-case word and number tokens of the model name.

    Sources: normalized_name and every value of the key=value pairs in
    subject_features_extra (e.g. model_config=xai/grok-3-mini-low). Lets an
    unseen name share tokens (family, version, size) with training names.
    """
    values = [v for _, sep, v in (part.partition("=") for part in str(extra).split(";")) if sep]
    return sorted(set(re.findall(r"[a-z]+|\d+(?:\.\d+)?", " ".join([str(name)] + values).lower())))


class CategoricalEncoder:
    """Field-wise one-hot: train-only categories, missing -> "", unknown -> zeros.

    Only fields that predict() receives in the subject record are accepted.
    subject_id, benchmark_id and outcomes can never be features here.

    Optional structured features follow the one-hot columns (off by default):
    date = (scaled release year, has-date flag), with train-only mean/std and
    missing/unparseable -> (0, 0); name_vocabulary = multi-hot over train-only
    name tokens, unknown tokens -> zeros.
    """

    def __init__(self, categories, date=None, name_vocabulary=None):
        if not categories or any(k not in ALL_SUBJECT_FIELDS for k in categories):
            raise ValueError("Expected a nonempty subset of the predict() subject fields.")
        self.categories = {k: list(v) for k, v in categories.items()}
        self.lookup, offset = {}, 0
        for field, values in self.categories.items():
            if not values or len(set(values)) != len(values):
                raise ValueError("Categories must be nonempty and unique.")
            self.lookup[field] = {value: offset + i for i, value in enumerate(values)}
            offset += len(values)
        self.groups = list(self.categories)  # dropout groups: one per field, then one per structured feature
        sizes = [len(v) for v in self.categories.values()]
        if (date is not None or name_vocabulary is not None) and not set(STRUCTURED_SOURCE_FIELDS) <= set(self.categories):
            raise ValueError("Structured subject features need " + ", ".join(STRUCTURED_SOURCE_FIELDS) + " among the fields.")
        self.date = None if date is None else dict(mean=float(date["mean"]), std=float(date["std"]))
        if self.date is not None:
            if not self.date["std"] > 0:
                raise ValueError("Date scale must be positive.")
            self.groups.append("release_date#numeric"); sizes.append(2)
        self.name_vocabulary = None if name_vocabulary is None else list(name_vocabulary)
        if self.name_vocabulary is not None:
            if not self.name_vocabulary or len(set(self.name_vocabulary)) != len(self.name_vocabulary):
                raise ValueError("Name vocabulary must be nonempty and unique.")
            self.name_lookup = {t: i for i, t in enumerate(self.name_vocabulary)}
            self.groups.append("name#tokens"); sizes.append(len(self.name_vocabulary))
        self.categorical_dimensions = offset
        self.dimensions = int(sum(sizes))
        self.group_of_column = np.concatenate([np.full(n, i) for i, n in enumerate(sizes)])

    @classmethod
    def fit(cls, frame, fields, structured=()):
        if any(not isinstance(v, str) for f in fields for v in frame[f]):
            raise ValueError("Canonicalize missing metadata to strings first.")
        if set(structured) - set(STRUCTURED_SUBJECT_FEATURES):
            raise ValueError("Unknown structured subject feature.")
        date = vocabulary = None
        if structured:
            if not set(STRUCTURED_SOURCE_FIELDS) <= set(fields):
                raise ValueError("Structured subject features need " + ", ".join(STRUCTURED_SOURCE_FIELDS) + " among the fields.")
            records = frame[list(fields)].drop_duplicates()  # each distinct training subject record once
        if "date" in structured:
            years = np.sort([y for y in map(release_year, records["release_date"]) if not np.isnan(y)])
            if not len(years):
                raise ValueError("No training subject has a release date.")
            date = dict(mean=float(years.mean()), std=float(max(years.std(), 1 / 12)))
        if "name_tokens" in structured:
            vocabulary = sorted({t for name, extra in zip(records["normalized_name"], records["subject_features_extra"])
                                 for t in subject_name_tokens(name, extra)})
        return cls({f: sorted(frame[f].unique()) for f in fields}, date, vocabulary)

    def structured_state(self):
        """Checkpoint payload that rebuilds the structured features ({} when unused)."""
        state = {}
        if self.date is not None:
            state["date"] = dict(self.date)
        if self.name_vocabulary is not None:
            state["name_vocabulary"] = list(self.name_vocabulary)
        return state

    def transform(self, frame):
        vectors = np.zeros((len(frame), self.dimensions), dtype=np.float32)
        for field, lookup in self.lookup.items():
            idx = frame[field].map(lookup).fillna(-1).to_numpy(dtype=int)
            known = idx >= 0
            vectors[np.flatnonzero(known), idx[known]] = 1
        offset = self.categorical_dimensions
        if self.date is not None:
            years = np.array([release_year(v) for v in frame["release_date"]], dtype=float)
            known = ~np.isnan(years)
            scaled = (years[known] - self.date["mean"]) / self.date["std"]
            vectors[known, offset] = np.clip(scaled, -DATE_CLIP, DATE_CLIP)
            vectors[known, offset + 1] = 1
            offset += 2
        if self.name_vocabulary is not None:
            for row, (name, extra) in enumerate(zip(frame["normalized_name"], frame["subject_features_extra"])):
                for token in subject_name_tokens(name, extra):
                    if token in self.name_lookup:
                        vectors[row, offset + self.name_lookup[token]] = 1
        return vectors


def item_feature_tokens(text):
    """Parse 'key=value;key=value' item_features into categorical tokens.

    problem_idx values >= PROBLEM_INDEX_CAP share one token (as in the
    November 7 diagnosis). Missing/blank features give no tokens.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    tokens = []
    for part in text.split(";"):
        key, sep, value = part.partition("=")
        key, value = key.strip(), value.strip()
        if not key:
            continue
        if key == "problem_idx":
            try:
                value = str(min(int(value), PROBLEM_INDEX_CAP))
            except ValueError:
                pass
        tokens.append(f"{key}={value}" if sep else key)
    return tokens


class TokenEncoder:
    """Multi-hot over a training-fitted token vocabulary; unknown tokens -> zeros."""

    def __init__(self, vocabulary):
        vocabulary = list(vocabulary)
        if len(set(vocabulary)) != len(vocabulary):
            raise ValueError("Vocabulary must be unique.")
        self.vocabulary = vocabulary
        self.lookup = {t: i for i, t in enumerate(vocabulary)}
        self.dimensions = len(vocabulary)

    @classmethod
    def fit(cls, feature_strings):
        return cls(sorted({t for s in feature_strings for t in item_feature_tokens(s)}))

    def transform(self, feature_strings):
        vectors = np.zeros((len(feature_strings), self.dimensions), dtype=np.float32)
        for row, text in enumerate(feature_strings):
            for token in item_feature_tokens(text):
                if token in self.lookup:
                    vectors[row, self.lookup[token]] = 1
        return vectors


class ProposedIRT(nn.Module):
    """Scalar-ability 2PL with the same subject/item trunk shapes as FeatureIRT."""

    def __init__(self, subject_dim, item_dim, hidden_dim=64, dropout=0., head="2pl", relative_tower=False):
        super().__init__()
        if head not in HEAD_OUTPUTS:
            raise ValueError("head must be 2pl, 4pl or 4pl_ordered.")
        self.head = head
        self.student_net = nn.Sequential(
            nn.Linear(subject_dim, hidden_dim), nn.LayerNorm(hidden_dim),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1),
        )
        self.item_embed_proj = nn.Sequential(
            nn.Linear(item_dim, hidden_dim), nn.LayerNorm(hidden_dim),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim),
        )
        self.item_param_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, HEAD_OUTPUTS[head]),
        )
        # Optional second subject tower (created last, so existing models initialize exactly as
        # before). theta = student_net(context columns) + relative_net(relative columns). The
        # column masks are buffers set by set_relative_columns() and saved with the weights.
        self.relative_net = None
        if relative_tower:
            self.relative_net = nn.Sequential(
                nn.Linear(subject_dim, hidden_dim), nn.LayerNorm(hidden_dim),
                nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1),
            )
            self.register_buffer("relative_mask", torch.zeros(subject_dim))
            self.register_buffer("context_mask", torch.ones(subject_dim))

    def set_relative_columns(self, columns):
        """Route these subject columns to the relative tower only; all others to the main tower."""
        mask = torch.zeros_like(self.relative_mask)
        mask[torch.as_tensor(columns, dtype=torch.long, device=mask.device)] = 1
        if not 0 < mask.sum() < len(mask):
            raise ValueError("The relative tower needs some, but not all, subject columns.")
        self.relative_mask.copy_(mask)
        self.context_mask.copy_(1 - mask)

    def relative_ability(self, subjects):
        return self.relative_net(subjects * self.relative_mask).flatten()

    def item_parameters(self, items):
        """(b, a) for 2PL; (b, a, c, d) for the 4PL heads."""
        raw = self.item_param_head(self.item_embed_proj(items))
        b = raw[:, 0]
        a = F.softplus(raw[:, 1]) + A_FLOOR
        if self.head == "2pl":
            return b, a
        c = 0.3 * torch.sigmoid(raw[:, 2])
        d = (torch.sigmoid(raw[:, 3]) if self.head == "4pl"
             else c + (1 - c) * torch.sigmoid(raw[:, 3]))
        return b, a, c, d

    def ability(self, subjects):
        if self.relative_net is None:
            return self.student_net(subjects).flatten()
        return self.student_net(subjects * self.context_mask).flatten() + self.relative_ability(subjects)

    @staticmethod
    def logit(theta, b, a):
        return a * (theta - b)

    @staticmethod
    def probability(theta, b, a, c=None, d=None):
        p = torch.sigmoid(a * (theta - b))
        return p if c is None else c + (d - c) * p

    def logits(self, subjects, items):
        if self.head != "2pl":
            raise ValueError("Only the 2PL head has a plain logit output.")
        b, a = self.item_parameters(items)
        return self.logit(self.ability(subjects), b, a)

    def forward(self, subjects, items):
        return self.probability(self.ability(subjects), *self.item_parameters(items))
