"""
Environnement Gymnasium pour EGGNOGG+.

Changements par rapport à la version précédente :
- Ajout de self.phase (curriculum), settable via set_phase(), pour
  activer plus tard des termes de reward spécifiques (ex: progression
  de salle) sans dupliquer l'environnement. Actuellement, seul le
  reward de combat est actif quel que soit la phase (TODO plus bas).
- _compute_reward reste TOUJOURS exprimé du point de vue du joueur
  GAUCHE. L'alternance de côté (agent_plays_left) est gérée côté
  script d'entraînement (ppo_eggnogg.py), qui inverse le reward
  quand l'agent principal joue à droite. Rien à changer ici pour ça.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pydirectinput
from time import sleep
import time
import game_interface.game_interface as gi

import torch
import torch.nn.functional as F
import numpy as np
from agent.keys import KEYS

def normalize_obs(obs: torch.Tensor):
    """Normalise les observations pour l'entraînement."""
    obs = obs.clone()
    
    normalized_obs = F.normalize(obs, p=2, dim=0)
    
    # Column-wise min-max normalization
    # data = obs.detach().cpu().numpy()
    # normalized = (data - np.min(data, axis=1, keepdims=True)) / (np.max(data, axis=1, keepdims=True) - np.min(data, axis=1, keepdims=True))   
    # obs = torch.tensor(normalized, dtype=torch.float32)

    return normalized_obs


pydirectinput.PAUSE = 0.001
pydirectinput.FAILSAFE = True

SINGLE_FRAME_STATE_SIZE = 74

TIMEOUT_DURATION = 20

FRAME_STACK = 1


class EggnoggEnv(gym.Env):
    """Environnement Gymnasium autour d'une instance d'EGGNOGG+."""

    metadata = {"render_modes": []}

    def __init__(self, process_handle=None):
        super().__init__()

        self.process = process_handle

        self.action_space = spaces.MultiDiscrete([3, 2, 2, 3])  # joueur gauche + joueur droit

        obs_size = SINGLE_FRAME_STATE_SIZE * FRAME_STACK
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_size,), dtype=np.float32
        )

        self._frame_buffer = np.zeros(
            (FRAME_STACK, SINGLE_FRAME_STATE_SIZE), dtype=np.float32
        )
        self._frame_buffer_enemy = np.zeros(
            (FRAME_STACK, SINGLE_FRAME_STATE_SIZE), dtype=np.float32
        )

        self.start_time = time.perf_counter()
        self.frame_count = 0

        self.frame_start_time = time.perf_counter()

        gi.init_game_interface()

        self.past_inputs = [0, 0, 0, 0]

        self.past_dead = (False, False)

        self.timeout_counter = time.time() + TIMEOUT_DURATION

        self.reseting = False

    def _read_raw_state(self) -> np.ndarray:
        return gi.fetch_game_snapshot().to_array()[1:] # Exclure le timestamp, qui est inutile pour l'entraînement

    def _send_action(self, action: np.ndarray) -> None:
        if (self.past_inputs[0] != action[0]):
            if (self.past_inputs[0] == 2):
                pydirectinput.keyUp(KEYS["left_l"])
            if (self.past_inputs[0] == 1):
                pydirectinput.keyUp(KEYS["right_l"])

        if (self.past_inputs[3] != action[3]):
            if (self.past_inputs[3] == 1):
                pydirectinput.keyUp(KEYS["up_l"])
            if (self.past_inputs[3] == 2):
                pydirectinput.keyUp(KEYS["down_l"])

        if (action[0] == 2):
            pydirectinput.keyDown(KEYS["left_l"])
        elif (action[0] == 1):
            pydirectinput.keyDown(KEYS["right_l"])

        if (action[1] == 1):
            pydirectinput.press(KEYS["jump_l"])

        if (action[2] == 1):
            pydirectinput.press(KEYS["attack_l"])

        if (action[3] == 1):
            pydirectinput.keyDown(KEYS["up_l"])
        elif (action[3] == 2):
            pydirectinput.keyDown(KEYS["down_l"])

        self.past_inputs = action

    def _advance_frames(self) -> None:
        elapsed = time.perf_counter() - self.frame_start_time
        if (elapsed < 1 / 60):
            sleep(1 / 60 - elapsed)
        # self.frame_start_time = time.perf_counter()

    def _compute_reward(self, prev_state: np.ndarray, new_state: np.ndarray) -> float:
        """
        Reward TOUJOURS du point de vue du joueur GAUCHE.
        C'est le script d'entraînement qui l'inverse si l'agent
        principal joue à droite ce round-là.
        """
        reward = 0
        # if (prev_state[5] > new_state[5]):
        #     reward += 1
        # if (prev_state[4] > new_state[4]):
        #     reward += -1

        # if (prev_state[23] > new_state[23]):
        #     reward += 0.1

        # if (self.past_dead[0] != self.memReader.getMemDeaths()[0]):
        #     reward += -5
        #     print(f"Left player is lost, reward: {reward}")

        # if (self.past_dead[1] != self.memReader.getMemDeaths()[1]):
        #     reward += 5
        #     print(f"Right player is lost, reward: {reward}")

        # TODO (phase "self_play_rooms") : une fois l'adresse mémoire du
        # numéro de salle trouvée, ajouter ici un bonus/malus symétrique
        # sur le changement de salle, actif seulement si self.phase ==
        # "self_play_rooms" :
        #
        # if self.phase == "self_play_rooms":
        #     if new_state[ROOM_IDX] > prev_state[ROOM_IDX]:
        #         reward += 5.0   # le joueur gauche a avancé d'une salle
        #     elif new_state[ROOM_IDX] < prev_state[ROOM_IDX]:
        #         reward -= 5.0

        return reward

    def _is_round_over(self, state: np.ndarray) -> bool:

        deads = (state[10] < 440, state[0] > 5370)

        if (deads[0] or deads[1]):
            print(f"{ 'Left' if deads[0] else 'Right' } is lost, round is over.")
            return True

        # if self.timeout_counter < time.time():
        #     self.timeout_counter = time.time() + TIMEOUT_DURATION
        #     return True

        return False

    def _reset_game_round(self) -> None:
        if (self.reseting):
            return
        else:
            self.reseting = True

        pydirectinput.PAUSE = 0.1

        elapsed_time = time.perf_counter() - self.start_time
        print(f"Step per second: {self.frame_count / elapsed_time:.2f}")

        self.past_inputs = [0, 0, 0, 0]

        self.timeout_counter = time.time() + TIMEOUT_DURATION

        pydirectinput.keyUp(KEYS["up_l"])
        pydirectinput.keyUp(KEYS["down_l"])
        pydirectinput.keyUp(KEYS["left_l"])
        pydirectinput.keyUp(KEYS["right_l"])

        print("new round")
        pydirectinput.press('esc')
        sleep(0.1)
        pydirectinput.press(KEYS["left_l"])
        sleep(0.1)
        
        pydirectinput.press(KEYS["left_l"])
        sleep(0.1)
        
        pydirectinput.press(KEYS["up_l"])
        sleep(0.1)
        
        pydirectinput.press(KEYS["jump_l"])
        sleep(0.1)
        
        pydirectinput.press(KEYS["jump_l"])
        sleep(0.1)
        
        pydirectinput.press(KEYS["jump_l"])
        
        # pydirectinput.press(KEYS["attack_l"])
        # pydirectinput.press(KEYS["attack_l"])
        # pydirectinput.press(KEYS["attack_l"])

        self.frame_count = 0
        self.start_time = time.perf_counter()

        pydirectinput.PAUSE = 0.001
        self.reseting = False

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self._reset_game_round()

        raw_state = self._read_raw_state()
        self._frame_buffer[:] = raw_state

        observation = self._frame_buffer.flatten()
        info = {}
        return observation, info

    def step(self, actions):
        self.frame_start_time = time.perf_counter()
        self.frame_count += 1
        prev_raw_state = self._frame_buffer[-1].copy()

        action = actions[:4]

        self._send_action(action)
        self._advance_frames()

        new_raw_state = self._read_raw_state()

        self._frame_buffer = np.roll(self._frame_buffer, shift=-1, axis=0)
        self._frame_buffer[-1] = new_raw_state

        reward = self._compute_reward(prev_raw_state, new_raw_state)
        terminated = self._is_round_over(new_raw_state)
        truncated = False

        observation = new_raw_state#self._frame_buffer.flatten()
        print(observation.shape)
        observation = normalize_obs(torch.tensor(observation, dtype=torch.float32))

        info = {
            
        }

        if (terminated):
            info["final_info"] = [{"episode": {"r": reward, "l": 0, "t": 0}}]

        return observation, reward, terminated, truncated, info

    def close(self):
        pass


gym.register(
    id="base",
    entry_point="training_env:EggnoggEnv",
)


if __name__ == "__main__":
    env = gym.make("base")
    obs, info = env.reset()

    for _ in range(1000):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()

    env.close()