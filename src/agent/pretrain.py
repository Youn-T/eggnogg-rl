# from agent import Agent, make_agent
# import numpy as np
# import torch
# from torch.optim import Adam

# def load_dataset(path):
#     return np.load(path, allow_pickle=True)


# if __name__ == "__main__":
#     dataset = load_dataset("data/samples/2026-12-07_215353/sample_1000.npz")
    
#     print(dataset["snapshot_buffer"][:5])
    
#     agent = make_agent(75)
#     # optimizer = Adam(agent.parameters(), lr=1e-3)


"""
Pré-entraînement par imitation (behavior cloning) de l'Agent EGGNOGG+.

N'a PAS besoin que le jeu soit lancé.

Format du dataset (.npz), N échantillons dans l'ordre chronologique :
  obs      (N, D)  float32  observation EXACTE que verra le réseau
                            (frames empilées, features finales).
                            Pour le joueur de droite : déjà passée par
                            obsToEnemy.
  actions  (N, 4)  int      [déplacement, saut, attaque, épée haut/bas]
                            Pour le joueur de droite : action horizontale
                            déjà inversée (flip_h).
  weights  (N,)    float    OPTIONNEL. Poids de l'échantillon (ex: 1.0 pour
                            les actions du gagnant du round, 0.3 pour le
                            perdant).
  returns  (N,)    float    OPTIONNEL. Retour actualisé (même reward et même
                            gamma que PPO). S'il est fourni, la tête value
                            (critic) est pré-entraînée aussi.

Le split train/validation est fait par blocs chronologiques (les derniers
val_frac des données), pas au hasard, pour éviter qu'une même séquence de
jeu se retrouve des deux côtés.

Sortie : un checkpoint {"agent": state_dict, "iteration": 0, ...} que
ppo_eggnogg.py charge avec --init-checkpoint. Volontairement sans état
d'optimiseur (le learning rate de PPO n'est pas celui du BC).
"""

import os
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
import tyro

from agent.agent_eggnongg import make_agent, PLAYER_NVEC
import torch
import torch.nn.functional as F
import numpy as np
from agent.data_loader import data_loader

def normalize_obs(obs: torch.Tensor):
    """Normalise les observations pour l'entraînement."""
    obs = obs.clone()
    
    normalized_obs = F.normalize(obs, p=2, dim=0)
    
    # Column-wise min-max normalization
    # data = obs.detach().cpu().numpy()
    # normalized = (data - np.min(data, axis=1, keepdims=True)) / (np.max(data, axis=1, keepdims=True) - np.min(data, axis=1, keepdims=True))   
    # obs = torch.tensor(normalized, dtype=torch.float32)

    return normalized_obs

@dataclass
class Args:
    data: str = "data/samples/"
    out: str = "checkpoints_pretrain/bc_init.pt"
    epochs: int = 40
    batch_size: int = 512
    lr: float = 1e-3
    val_frac: float = 0.1
    obs_noise: float = 0.01
    """Bruit gaussien ajouté aux observations à l'entraînement (robustesse)."""
    critic_coef: float = 0.5
    class_weight_power: float = 0.5
    """0 = pas de rééquilibrage, 1 = rééquilibrage complet des classes.
    0.5 est un compromis : les 'ne rien changer' dominent (>80%) mais
    ne doivent pas écraser les actions rares (saut, attaque, lancer)."""
    prev_action_cols: str = ""
    """Colonnes 'début:fin' des entrées qui contiennent l'action précédente de l'agent
    (ex: '96:100'). Vide = désactivé."""
    prev_action_dropout: float = 0.5
    """Probabilité de masquer ces entrées à l'entraînement. Sans ça, le réseau peut
    apprendre à recopier l'action précédente (très prédictive dans les données
    humaines) au lieu de réagir à l'état : bon score de validation, mauvais en jeu."""
    seed: int = 1

def load_dataset(path):
    snapshot_buffer = []
    actions_buffer = []
    i=0
    j=0
    for file in os.listdir(path):
        if file.endswith(".npz"):
            data = np.load(os.path.join(path, file), allow_pickle=True)
            
            
            if (i==0):
                i=1
                snapshot_buffer=data["snapshot_buffer"]
            else:
                snapshot_buffer = np.concatenate([snapshot_buffer, data["snapshot_buffer"]], axis=0)
                
            if (j==0):
                j=1
                actions_buffer=data["actions_buffer"]
            else:
                actions_buffer = np.concatenate([actions_buffer, data["actions_buffer"]], axis=0)
            

    return {"snapshot_buffer": snapshot_buffer, "actions_buffer": actions_buffer}

def main():
    args = tyro.cli(Args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------- Chargement et vérifications ----------------
    
    
    
    
    
    # d = load_dataset(args.data)
    d = data_loader(args.data)
    obs = torch.tensor(d["snapshot_buffer"], dtype=torch.float32)
    # print(obs.mean(), obs.std())
    # obs = normalize_obs(obs)    
    # print(obs.mean(), obs.std())
    vals, idxs = torch.max(obs.abs(), dim=0)
    # print(obs[:10])
    print(obs[:,-1].min())
    
    mask = (obs > 1).any(dim=1)
    print(obs[mask][:10]) 
    
    # print(obs.where(condition=))
    # print(vals, idxs)
    # print(obs.shape)
    # print(obs[idxs[0]])
    act = torch.tensor(d["actions_buffer"][:, 0, :], dtype=torch.long)
    n, obs_dim = obs.shape
    assert act.shape == (n, len(PLAYER_NVEC)), f"actions attendues (N, {len(PLAYER_NVEC)}), reçu {tuple(act.shape)}"
    for h, k in enumerate(PLAYER_NVEC):
        assert int(act[:, h].min()) >= 0 and int(act[:, h].max()) < k, f"tête {h} : valeurs hors [0, {k})"
    assert torch.isfinite(obs).all(), "NaN/inf dans les observations"
    assert float(obs.abs().max()) <= 1.5, "observations hors de l'échelle [-1, 1] : normalisation oubliée ?"

    w =torch.ones(n)# torch.tensor(d["weights"], dtype=torch.float32) if "weights" in d.files else torch.ones(n)
    ret = None#torch.tensor(d["returns"], dtype=torch.float32) if "returns" in d.files else None

    n_val = max(1, int(n * args.val_frac))
    n_tr = n - n_val
    print(f"{n} échantillons ({n_tr} train / {n_val} val), obs_dim={obs_dim}, device={device}")

    pa = None  # (début, fin) des colonnes "action précédente"
    if args.prev_action_cols:
        pa_s, pa_e = (int(v) for v in args.prev_action_cols.split(":"))
        assert 0 <= pa_s < pa_e <= obs_dim, "prev_action_cols hors de l'observation"
        pa = (pa_s, pa_e)

    obs, act, w = obs.to(device), act.to(device), w.to(device)
    if ret is not None:
        ret = ret.to(device)

    # ---------------- Poids de classes (par tête) ----------------
    cw = []
    for h, k in enumerate(PLAYER_NVEC):
        counts = torch.bincount(act[:n_tr, h], minlength=k).float()
        freq = (counts / counts.sum()).clamp(min=1e-4)
        c = freq ** (-args.class_weight_power)
        c = c / (c * freq).sum()  # espérance du poids = 1 sous la distribution des données
        cw.append(c)
        print(f"  tête {h} : fréquences {[round(float(x), 3) for x in freq]}")

    agent = make_agent(obs_dim).to(device)
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    def losses(x, a, wt, r):
        hidden = agent.trunk(x)
        logits = torch.split(agent.actor(hidden), PLAYER_NVEC, dim=1)
        pol = 0.0
        for h, lg in enumerate(logits):
            pol = pol + F.cross_entropy(lg, a[:, h], weight=cw[h], reduction="none")
        pol = (pol * wt).mean()
        crit = torch.zeros((), device=x.device)
        if r is not None:
            crit = F.mse_loss(agent.critic(hidden).squeeze(-1), r)
        return pol, crit, logits

    @torch.no_grad()
    def evaluate(zero_prev=False):
        agent.eval()
        x, a, wt = obs[n_tr:], act[n_tr:], w[n_tr:]
        if zero_prev and pa is not None:
            x = x.clone()
            x[:, pa[0]:pa[1]] = 0.0
        r = ret[n_tr:] if ret is not None else None
        pol, crit, logits = losses(x, a, wt, r)
        stats = []
        for h, lg in enumerate(logits):
            pred = lg.argmax(1)
            acc = (pred == a[:, h]).float().mean().item()
            base = torch.bincount(a[:, h], minlength=PLAYER_NVEC[h]).max().item() / len(a)
            nz = a[:, h] != 0
            rec = (pred[nz] == a[nz, h]).float().mean().item() if nz.any() else float("nan")
            stats.append((acc, base, rec))
        return pol.item(), crit.item(), stats

    # ---------------- Entraînement ----------------
    best = float("inf")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        agent.train()
        perm = torch.randperm(n_tr, device=device)
        tot = 0.0
        for i in range(0, n_tr, args.batch_size):
            idx = perm[i:i + args.batch_size]
            x = obs[idx]
            if args.obs_noise > 0:
                x = x + args.obs_noise * torch.randn_like(x)
            if pa is not None and args.prev_action_dropout > 0:
                drop = (torch.rand(len(idx), 1, device=device) < args.prev_action_dropout).float()
                x = x.clone()
                x[:, pa[0]:pa[1]] = x[:, pa[0]:pa[1]] * (1.0 - drop)
            pol, crit, _ = losses(x, act[idx], w[idx], ret[idx] if ret is not None else None)
            loss = pol + args.critic_coef * crit
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
            opt.step()
            tot += pol.item() * len(idx)
        sched.step()

        v_pol, v_crit, stats = evaluate()
        s = " | ".join(f"t{h}: acc {a:.2f} (base {b:.2f}) rappel-actif {r:.2f}" for h, (a, b, r) in enumerate(stats))
        print(f"epoch {epoch:02d}  train {tot / n_tr:.3f}  val {v_pol:.3f}  critic {v_crit:.3f}  || {s}")
        if pa is not None:
            _, _, st0 = evaluate(zero_prev=True)
            s0 = " | ".join(f"t{h}: acc {acc:.2f}" for h, (acc, _, _) in enumerate(st0))
            print(f"           sans action précédente -> {s0}")

        if v_pol < best:
            best = v_pol
            print("saving")
            torch.save({"agent": agent.state_dict(), "iteration": 0, "obs_dim": obs_dim, "nvec": PLAYER_NVEC}, args.out)

    print(f"Meilleur val={best:.3f} -> {args.out}")
    print("Lecture : 'acc' doit dépasser 'base' (prédire toujours la classe majoritaire). "
          "'rappel-actif' = part des actions non nulles correctement prédites.")


if __name__ == "__main__":
    main()