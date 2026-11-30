"""Vector IRT with a CAVIA context that resets for every subject–benchmark task."""

import torch
from torch import nn


MODEL_VERSION = "cavia_irt_vector_v1"
PROBABILITY_EPSILON = 1e-6


class CaviaIRT(nn.Module):
    def __init__(self, subject_dim, item_dim, hidden_dim=64, ability_dim=8, head="2pl"):
        super().__init__()
        if head not in ("2pl", "4pl_ordered"):
            raise ValueError("Choose a 2PL or ordered 4PL item head.")
        self.head = head
        self.ability_dim = ability_dim
        self.subject_net = nn.Sequential(
            nn.Linear(subject_dim, hidden_dim), nn.LayerNorm(hidden_dim),
            nn.GELU(), nn.Linear(hidden_dim, ability_dim),
        )
        item_outputs = ability_dim + (1 if head == "2pl" else 3)
        self.item_net = nn.Sequential(
            nn.Linear(item_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, item_outputs),
        )

    def item_parameters(self, items):
        values = self.item_net(items)
        discrimination, difficulty = values[..., :self.ability_dim], values[..., self.ability_dim]
        if self.head == "2pl":
            return discrimination, difficulty
        guessing = .3 * values[..., -2].sigmoid()
        ceiling = guessing + (1 - guessing) * values[..., -1].sigmoid()
        return discrimination, difficulty, guessing, ceiling

    @staticmethod
    def logits(ability, discrimination, difficulty, guessing=None, ceiling=None):
        latent = (discrimination * ability.unsqueeze(-2)).sum(dim=-1) - difficulty
        if guessing is None:
            return latent
        probability = guessing + (ceiling - guessing) * latent.sigmoid()
        return torch.logit(probability, eps=PROBABILITY_EPSILON)

    def correction(self, ability, discrimination, difficulty, labels, step_size, steps,
                   guessing=None, ceiling=None, context_l2=0.0):
        """Gradient descent in the context only, starting at zero for this task."""
        if context_l2 < 0:
            raise ValueError("context_l2 must be nonnegative.")
        delta = torch.zeros_like(ability)
        if labels.shape[-1] == 0:
            return delta
        for _ in range(steps):
            latent_success = self.logits(ability + delta, discrimination, difficulty).sigmoid()
            residual = latent_success - labels
            if guessing is not None:
                span = ceiling - guessing
                probability = guessing + span * latent_success
                safe = probability.clamp(PROBABILITY_EPSILON, 1 - PROBABILITY_EPSILON)
                derivative = span * latent_success * (1 - latent_success)
                residual = (safe - labels) * derivative / (safe * (1 - safe))
                residual = torch.where(probability == safe, residual, 0.)
            # Exact gradient of mean support BCE (+ 0.5 * context_l2 * ||delta||^2) w.r.t. delta.
            # Its graph stays attached during meta-training so query loss differentiates through the update.
            gradient = (discrimination * residual.unsqueeze(-1)).mean(dim=-2)
            if context_l2:
                gradient = gradient + context_l2 * delta
            delta = delta - step_size * gradient
        return delta

    def episode_logits(self, subjects, items, labels, support_size, step_size, steps, context_l2=0.0):
        """Score query items after updating on the first support_size item positions."""
        ability = self.subject_net(subjects)
        discrimination, difficulty, *bounds = self.item_parameters(items)
        delta = self.correction(ability, discrimination[..., :support_size, :],
                                difficulty[..., :support_size], labels[..., :support_size], step_size, steps,
                                *(bound[..., :support_size] for bound in bounds), context_l2=context_l2)
        return self.logits(ability + delta, discrimination[..., support_size:, :], difficulty[..., support_size:],
                           *(bound[..., support_size:] for bound in bounds))
