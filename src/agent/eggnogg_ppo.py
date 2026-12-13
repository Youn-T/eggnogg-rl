# Basé sur CleanRL ppo.py (https://docs.cleanrl.dev/rl-algorithms/ppo/#ppopy)
#
# Écarts par rapport à la version d'origine (CartPole) :
#   1. L'Agent vient de agent.py (tronc partagé + 4 têtes d'action, créé avec obs_dim et nvec,
#      sans dépendre de l'environnement).
#   2. L'espace d'action est MultiDiscrete (un joueur) au lieu de Discrete.
#   3. Départ optionnel depuis un checkpoint d'imitation (--init-checkpoint) : le critic est
#      calibré d'abord (politique gelée), puis une pénalité KL vers la politique imitée
#      décroît progressivement.
#   4. Les épisodes sont suivis ici, à partir de reward et done, au lieu de dépendre de
#      RecordEpisodeStatistics et de infos["final_info"] (dont le format change selon la
#      version de gymnasium).
#   5. Sauvegarde périodique des checkpoints.
#
# Hypothèse : l'env expose UN joueur contrôlé par l'agent (action_space = MultiDiscrete(PLAYER_NVEC)).
# L'adversaire est géré à l'intérieur de l'env (scripté, ou une ancienne version chargée par l'env).
import copy
import importlib
import os
import random
import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.utils.tensorboard import SummaryWriter

from agent.agent_eggnongg import Agent, PLAYER_NVEC


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""

    # Environnement
    env_module: str = "training_env"
    """module Python importé avant gym.make : il doit appeler gym.register(...)"""
    env_id: str = "base"
    """the id of the environment"""

    # Algorithm specific arguments
    total_timesteps: int = 500000
    """total timesteps of the experiments"""
    learning_rate: float = 2.5e-4
    """the learning rate of the optimizer"""
    num_envs: int = 1
    """the number of parallel game environments (1 tant qu'il n'y a qu'une instance du jeu)"""
    num_steps: int = 128
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 4
    """the number of mini-batches"""
    update_epochs: int = 4
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.01
    """coefficient of the entropy (mettre ~0.002 quand on part de l'imitation)"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float = None
    """the target KL divergence threshold"""

    # Départ depuis l'imitation
    init_checkpoint: str = "checkpoints_pretrain/bc_init.pt"
    """checkpoint produit par pretrain_bc.py (vide = départ aléatoire)"""
    critic_warmup_iters: int = 20
    """itérations pendant lesquelles seul le critic apprend (si init_checkpoint)"""
    bc_kl_coef: float = 0.5
    """poids de la pénalité KL vers la politique imitée (0 = désactivée)"""
    bc_kl_decay_iters: int = 200
    """itérations sur lesquelles cette pénalité décroît linéairement jusqu'à 0"""
    save_every: int = 10
    """sauvegarde du checkpoint toutes les N itérations (et à la fin)"""

    # to be filled in runtime
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


def make_env(env_id):
    def thunk():
        return gym.make(env_id)

    return thunk


def make_vector_env(env_id, num_envs):
    """
    Envs vectorisés avec reset immédiat (comportement de CleanRL / gymnasium 0.29) :
    quand un épisode se termine, l'observation renvoyée est déjà celle du nouvel épisode.
    Le mode par défaut de gymnasium >= 1.0 diffère (le reset est différé d'un step, avec un
    faux step de reward 0 intercalé), ce qui fausserait l'apprentissage.
    """
    ver = tuple(int(v) for v in gym.__version__.split(".")[:2])
    kwargs = {}
    if hasattr(gym.vector, "AutoresetMode"):
        kwargs["autoreset_mode"] = gym.vector.AutoresetMode.SAME_STEP
    elif ver >= (1, 0):
        raise RuntimeError(
            f"gymnasium {gym.__version__} : reset différé non configurable. "
            "Installe gymnasium>=1.1 ou gymnasium==0.29.1."
        )
    return gym.vector.SyncVectorEnv([make_env(env_id) for _ in range(num_envs)], **kwargs)


if __name__ == "__main__":
    args = tyro.cli(Args)
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # env setup
    importlib.import_module(args.env_module)  # exécute gym.register(...)
    envs = make_vector_env(args.env_id, args.num_envs)
    assert isinstance(envs.single_action_space, gym.spaces.MultiDiscrete), "only MultiDiscrete action space is supported"
    assert list(envs.single_action_space.nvec) == PLAYER_NVEC, (
        f"action_space {list(envs.single_action_space.nvec)} != PLAYER_NVEC {PLAYER_NVEC} (agent.py)"
    )

    obs_dim = int(np.prod(envs.single_observation_space.shape))
    agent = Agent(obs_dim, PLAYER_NVEC).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    # Départ depuis l'imitation
    agent_ref = None
    if args.init_checkpoint:
        ck = torch.load(args.init_checkpoint, map_location=device)
        assert ck.get("obs_dim") == obs_dim, (
            f"obs_dim du checkpoint ({ck.get('obs_dim')}) != observation de l'env ({obs_dim}) : "
            "le format d'état a changé depuis l'enregistrement des données"
        )
        assert list(ck.get("nvec", PLAYER_NVEC)) == PLAYER_NVEC, "nvec du checkpoint != PLAYER_NVEC"
        agent.load_state_dict(ck["agent"])
        if args.bc_kl_coef > 0:
            agent_ref = copy.deepcopy(agent).eval()
            for p in agent_ref.parameters():
                p.requires_grad_(False)
        print(f"Départ depuis l'imitation : {args.init_checkpoint}")

    def set_policy_trainable(flag: bool):
        for p in list(agent.trunk.parameters()) + list(agent.actor.parameters()):
            p.requires_grad_(flag)

    # ALGO Logic: Storage setup
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)

    # Suivi des épisodes (indépendant de RecordEpisodeStatistics et de final_info)
    ep_return = np.zeros(args.num_envs)
    ep_length = np.zeros(args.num_envs, dtype=int)

    os.makedirs("checkpoints", exist_ok=True)
    ckpt_path = f"checkpoints/{run_name}_latest.pt"

    def save_checkpoint(iteration):
        torch.save({
            "agent": agent.state_dict(),
            "optimizer": optimizer.state_dict(),
            "iteration": iteration,
            "obs_dim": obs_dim,
            "nvec": PLAYER_NVEC,
        }, ckpt_path)

    for iteration in range(1, args.num_iterations + 1):
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        # Calibrage du critic (politique gelée) puis pénalité KL décroissante
        warmup = bool(args.init_checkpoint) and iteration <= args.critic_warmup_iters
        set_policy_trainable(not warmup)
        bc_coef = args.bc_kl_coef * max(0.0, 1.0 - (iteration - 1) / max(1, args.bc_kl_decay_iters))

        for step in range(0, args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            # ALGO LOGIC: action logic
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
            done_np = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward, dtype=torch.float32).to(device).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(done_np).to(device)

            ep_return += reward
            ep_length += 1
            for i in np.flatnonzero(done_np):
                print(f"global_step={global_step}, episodic_return={ep_return[i]:.2f}, length={ep_length[i]}")
                writer.add_scalar("charts/episodic_return", ep_return[i], global_step)
                writer.add_scalar("charts/episodic_length", ep_length[i], global_step)
                ep_return[i] = 0.0
                ep_length[i] = 0

        # bootstrap value if not done
        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        # flatten the batch
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # Optimizing the policy and value network
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions.long()[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                if warmup:
                    # Seul le critic apprend : la politique imitée reste intacte.
                    loss = v_loss * args.vf_coef
                else:
                    loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef
                    if agent_ref is not None and bc_coef > 0:
                        loss = loss + bc_coef * agent.kl_from(agent_ref, b_obs[mb_inds])

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("charts/bc_kl_coef", bc_coef if agent_ref is not None else 0.0, global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        print("SPS:", int(global_step / (time.time() - start_time)))
        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

        if iteration % args.save_every == 0 or iteration == args.num_iterations:
            save_checkpoint(iteration)

    envs.close()
    writer.close()