# ===========================================================
# This file contains the code relative to the game interface
# Please refer to the doc before starting implementation
# ===========================================================

"""
    Snapshot format (75 floats):
    [0]   : timestamp (float)
    [1-10]: left player state (PlayerState)
    [11-20]: right player state (PlayerState)
    [21-72]: world swords (4 swords * 13 floats each)
    [73]  : direction (float)
    [74]  : room (int)
    
    PlayerState format (10 floats):
    [0] : x (float)
    [1] : y (float)
    [2] : vx (float)
    [3] : vy (float)
    [4] : life (int)
    [5] : has_sword (bool)
    [6] : sword_y (float)
    [7] : attacking (bool)
    [8] : jumping (bool)
    [9] : sliding (bool)
"""


from dataclasses import dataclass, fields
from pymem import Pymem
import numpy as np
import time
from tabulate import tabulate
import struct

class MemReader:
    def __init__(self, process_name: str):
        self.pm = Pymem(process_name)
        self.past_positions = np.zeros(4)

    def read_bytes(self, address: int, num_bytes: int) -> bytes:
        return self.pm.read_bytes(address, num_bytes)

    def read_int(self, address: int) -> int:
        return self.pm.read_int(address)

    def read_float(self, address: int) -> float:
        return self.pm.read_float(address)

mem_reader : MemReader = None 

# ===========================================================
# Constants
# ===========================================================

ADDR = {
    'l_pos_x':0x00542200, 'r_pos_x': 0x0054235C,
    'l_pos_y':0x00542204, 'r_pos_y': 0x00542360,
    'l_health': 0x00542276, 'r_health': 0x005423D2,  
    'l_has_sword': 0x005421ED, 'r_has_sword': 0x00542349,
    'l_sword_y': 0x0054223C, 'r_sword_y': 0x00542390,
    'l_jump': 0x00542288, 'r_jump': 0x005423E4,
    'l_attack': 0x0054225C, 'r_attack': 0x005423B8,
    'l_sliding': 0x005421EE, 'r_sliding': 0x0054234A,
    'l_vx': 0x00542210, 'r_vx':0x0054236C ,
    'l_vy': 0x00542214, 'r_vy':0x00542370
}

SWORDS = [0x00543508, 0x005433AC, 0x00543250, 0x005430F4, 0x00542F98, 0x00542E3C, 0x00542CE0, 0x00542B84, 0x00542A28, 0x005428CC, 0x00542770, 0x00542614, 0x005424B8]

# ===========================================================
# Game Interface Types & Classes
# ===========================================================

@dataclass(frozen=True)
class PlayerState:
    x: float
    y: float
    life: int            # octet brut : 100 = plein ; 0 ou 233 possibles à la mort
    has_sword: bool
    sword_y: float
    attacking: bool
    jumping: bool
    sliding: bool
    vx: float
    vy: float
    # Optionnel : adresse non trouvée à ce jour. À DÉCIDER AVANT de figer SCHEMA_VERSION.
    # (La garde haute/basse se déduit de sword_y - y dans les features : pas de champ dédié.)
    sword_x: float = float("nan")   # position x de l'épée (lancée ou au sol)
    
    def to_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.vx, self.vy, self.life, self.has_sword, self.sword_y, self.attacking, self.jumping, self.sliding], dtype=np.float32)
    
    def __str__(self):
        
        return f"{self.x:.2f}\t {self.y:.2f}\t {self.life}\t {self.has_sword}\t {self.sword_y:.2f}\t {self.attacking}\t {self.jumping}\t {self.sliding}"


@dataclass(frozen=True)
class WorldSword:
    x: float
    y: float
    vx: float
    vy: float
    
    def to_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.vx, self.vy], dtype=np.float32)

@dataclass(frozen=True)
class GameSnapshot:
    t: float             # time.perf_counter() au moment de la lecture
    left: PlayerState    # le joueur qui spawn à gauche (son but est à droite) : une IDENTITÉ,
    right: PlayerState   # pas "qui est physiquement à gauche" à cet instant
    direction: float     # octet GLOBAL 0x00541E0C (220 / 36). Hypothèse : sens dans lequel on a le droit
                         # d'avancer, PAS le regard d'un joueur : à vérifier avant d'en faire une feature
    room: int            # indice ABSOLU : 0 = salle centrale, négatif = côté gauche, positif = côté droit
    world_swords: list[WorldSword]  # Liste des épées dans le monde

    def swords_to_array(self) -> np.ndarray:
        complete = np.zeros(4*13, dtype=np.float32)
        for i, sword in enumerate(self.world_swords):
            complete[i*4:(i+1)*4] = sword.to_array()
            
        return complete

    def __str__(self):
        
        table = tabulate([self.left.to_array(), self.right.to_array()], headers=["x", "y","vx", "vy", "life", "has_sword", "sword_y", "attacking", "jumping", "sliding"], tablefmt="grid")
        return f"GameSnapshot(t={self.t:.3f}, direction={self.direction}, room={self.room})\n {table}\n\n"

    def to_array(self) -> np.ndarray:
        return np.concatenate([np.array([self.t]), self.left.to_array(), self.right.to_array(), self.swords_to_array(), np.array([self.direction, self.room], dtype=np.float32)])

@dataclass(frozen=True)
class Action:
    """
    Action dans le repère PHYSIQUE du jeu. L'interface ne connaît pas le miroir :
    flip_h est appliqué par l'appelant avant d'envoyer l'action du joueur de droite.
    """
    move: int      # 0 rien, 1 gauche, 2 droite
    jump: int      # 0/1 (appui unique)
    attack: int    # 0/1 (appui unique)
    stance: int    # 0 rien, 1 épée haute, 2 épée basse
    
# ===========================================================
# Fetch Logic
# ===========================================================
    

    
def init_game_interface() -> None:
    """
    Initialise l'interface de jeu. Doit être appelée avant fetch_game_snapshot().
    """
    global mem_reader
    mem_reader = MemReader("eggnoggplus.exe")
    
def generate_player_state(side: str) -> PlayerState:
    """
    Lit l'état d'un joueur (left ou right) et renvoie un PlayerState.
    """
    if side not in ['left', 'right']:
        raise ValueError("side must be 'left' or 'right'")
    
    x = mem_reader.read_float(ADDR[f'{side[0]}_pos_x'])
    y = mem_reader.read_float(ADDR[f'{side[0]}_pos_y'])
    life = int.from_bytes(mem_reader.read_bytes(ADDR[f'{side[0]}_health'], 1), 'big')
    # life = mem_reader.read_int(ADDR[f'{side[0]}_health'])
    has_sword = bool(not mem_reader.read_bytes(ADDR[f'{side[0]}_has_sword'], 1)[0])
    sword_y = mem_reader.read_float(ADDR[f'{side[0]}_sword_y'])
    attacking = bool(mem_reader.read_bytes(ADDR[f'{side[0]}_attack'], 1)[0])
    jumping = bool(not mem_reader.read_bytes(ADDR[f'{side[0]}_jump'], 1)[0])
    vx = mem_reader.read_float(ADDR[f'{side[0]}_vx'])
    vy = mem_reader.read_float(ADDR[f'{side[0]}_vy'])
    sliding = bool(mem_reader.read_bytes(ADDR[f'{side[0]}_sliding'], 1)[0])
    
    return PlayerState(
        x=x,
        y=y,
        life=life,
        has_sword=has_sword,
        sword_y=sword_y,
        attacking=attacking,
        jumping=jumping,
        vx=vx,
        vy=vy,
        sliding=sliding
    )
    
def fetch_world_swords() -> list[WorldSword]:
    swords: list[WorldSword] = []
    for _, pos_x_addr in enumerate(SWORDS):
        base_addr = pos_x_addr - 0x24
        raw = mem_reader.read_bytes(base_addr, 0x99)

        if raw[0x00] == 0:  # Slot vide ou épée déjà ramassée
            continue

        x, y = struct.unpack_from("<ff", raw, 0x24)
        if y > 150.0:  # Tombée hors de l'arène
            continue

        vx, vy = struct.unpack_from("<ff", raw, 0x34)
        state_flag = raw[0x98]
        is_flying = (state_flag == 0xFF) or (abs(vx) > 0.05) or (abs(vy) > 0.05)
        swords.append(WorldSword(x=x, y=y, vx=vx, vy=vy))

    return swords
    
def fetch_game_snapshot() -> GameSnapshot:
    """
    Lit l'état du jeu et renvoie un GameSnapshot.
    """
    def getDirection(self):
        # return self.pm.read_uchar(0x00541E0C)
        if (self.pm.read_uchar(0x00541E0C) == 220):
            return 1.0
        elif (self.pm.read_uchar(0x00541E0C) == 56):
            return -1.0
        else :
            return 0.0
            
    
    
    
    return GameSnapshot(
        t=time.perf_counter(),
        left=generate_player_state('left'),
        right=generate_player_state('right'),
        world_swords=fetch_world_swords(),
        direction=getDirection(mem_reader),
        room=mem_reader.read_int(0x00541E08)
    )