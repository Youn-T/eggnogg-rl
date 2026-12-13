import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

# Espace d'action d'UN joueur : [déplacement, saut, attaque, épée haut/bas]
PLAYER_NVEC = [3, 2, 2, 3]


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(self, obs_dim: int, nvec=PLAYER_NVEC):
        super().__init__()

        self.nvec = list(nvec)
        total_action_logits = sum(self.nvec)

        self.trunk = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
        )

        self.critic = layer_init(nn.Linear(256, 1), std=1.0)
        self.actor = layer_init(nn.Linear(256, total_action_logits), std=0.01)

    def get_value(self, x):
        hidden = self.trunk(x)
        return self.critic(hidden)

    def get_action_and_value(self, x, action=None):
        hidden = self.trunk(x)
        value = self.critic(hidden)

        logits = self.actor(hidden)
        split_logits = torch.split(logits, self.nvec, dim=1)
        multi_categoricals = [Categorical(logits=lg) for lg in split_logits]

        if action is None:
            action = torch.stack([cat.sample() for cat in multi_categoricals], dim=1)

        logprob = torch.stack([
            cat.log_prob(a) for a, cat in zip(action.T, multi_categoricals)
        ], dim=1).sum(dim=1)

        entropy = torch.stack([
            cat.entropy() for cat in multi_categoricals
        ], dim=1).sum(dim=1)

        return action, logprob, entropy, value

    def kl_from(self, ref, x):
        """
        KL(ref || self) sommée sur les cadrans d'action, moyennée sur le batch.
        Sert à garder la politique PPO proche de la politique imitée (ref,
        gelée) pendant les premières itérations.
        """
        with torch.no_grad():
            ref_split = torch.split(ref.actor(ref.trunk(x)), ref.nvec, dim=1)
        cur_split = torch.split(self.actor(self.trunk(x)), self.nvec, dim=1)
        kl = 0.0
        for r, c in zip(ref_split, cur_split):
            kl = kl + torch.distributions.kl_divergence(
                Categorical(logits=r), Categorical(logits=c)
            )
        return kl.mean()


def make_agent(obs_dim: int, nvec=PLAYER_NVEC) -> Agent:
    return Agent(obs_dim, nvec)