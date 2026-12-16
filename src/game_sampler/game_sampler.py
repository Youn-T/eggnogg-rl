import threading
import time
import warnings
import keyboard
import numpy as np
import game_interface.game_interface as gi
from datetime import datetime
import os
import json 
from agent.keys import KEYS

class InputBuffer:
    def __init__(self):
        self._lock = threading.Lock()
        self.active_keys: set[str] = set()
        self.just_pressed: set[str] = set()

        # Aligné avec GameSnapshot : index 0 = left, index 1 = right
        
        self.key_map = {
              [KEYS["up_l"]]: (0, 3, 1),   [KEYS["down_l"]]:   (0, 3, 2),
            [KEYS["left_l"]]: (0, 0, 2),  [KEYS["right_l"]]:   (0, 0, 1),
            [KEYS["jump_l"]]: (0, 1, 1), [KEYS["attack_l"]]:   (0, 2, 1),

              [KEYS["up_r"]]: (1, 3, 1),   [KEYS["down_r"]]:   (1, 3, 2),
            [KEYS["left_r"]]: (1, 0, 2),  [KEYS["right_r"]]:   (1, 0, 1),
            [KEYS["jump_r"]]: (1, 1, 1), [KEYS["attack_r"]]:   (1, 2, 1),
        }

    def add_input(self, key: str, event_type: str):
        if key not in self.key_map:
            return
        with self._lock:
            if event_type == "press":
                self.active_keys.add(key)
                self.just_pressed.add(key)
            elif event_type == "release":
                self.active_keys.discard(key)

    def next_frame(self) -> list[list[int]]:
        actions = [[0, 0, 0, 0], [0, 0, 0, 0]]
        with self._lock:
            # Capture même les appuis ultra-brefs (< 1 frame)
            keys_this_frame = self.active_keys | self.just_pressed
            self.just_pressed.clear()

        for key in keys_this_frame:
            player_idx, axis_idx, val = self.key_map[key]
            actions[player_idx][axis_idx] = val

        return actions

class GameSampler:
    def __init__(self, sample_interval=0.1, frame_per_file=1000):
        gi.init_game_interface()
        self.snapshot_buffer = []
        self.actions_buffer = []
        self.input_buffer = InputBuffer()
        self.input_array = []
        self.sample_interval = sample_interval
        self.frame_per_file = frame_per_file
        self.target_dt = sample_interval
        
        self.metadata = {
            "version": "1.3.2",
            "sample_interval": sample_interval,
            "start_time": time.perf_counter(),
            "session_id": datetime.now().strftime("%Y-%m-%d_%H%M%S"),
            "frame_count": 0,
            "frame_in_file": 0
        }
        
        self.directory = self.init_directory()
        

    def save_samples(self, filename: str):
        # Validity check
        if self.metadata["frame_in_file"] != len(self.snapshot_buffer) or self.metadata["frame_in_file"] != len(self.actions_buffer):
            warnings.warn(f"Frame count does not match the length of snapshot or actions buffer : {self.metadata['frame_in_file']} != {len(self.snapshot_buffer)} or {len(self.actions_buffer)}")
        
        np.savez_compressed(filename, metadata=self.metadata, snapshot_buffer=self.snapshot_buffer, actions_buffer=self.actions_buffer, input_array=self.input_array)

    def init_directory(self):
        directory = f"data/samples/{self.metadata['session_id']}"
        os.makedirs(directory, exist_ok=True)
        return directory
        
    def write_metadata(self, additional_info: dict):
        self.metadata.update(additional_info)
        del self.metadata['frame_in_file']
        metadata_filename = f"{self.directory}/run_info.json"
        with open(metadata_filename, "w") as f:
            json.dump(self.metadata, f, indent=4)
        
    def sample(self):
        """Main sampling loop."""
        def on_key_event(event : keyboard.KeyboardEvent):
            event.event_type
            if event.event_type == 'down':
                self.input_array.append({ "t": time.perf_counter(), "key": event.name, "type": "press" })
                
                # print(f"Key pressed: {event.name}")
                self.input_buffer.add_input(event.name, "press")
                
            if event.event_type == 'up':
                self.input_array.append({ "t": time.perf_counter(), "key": event.name, "type": "release" })
                
                # print(f"Key released: {event.name}")
                self.input_buffer.add_input(event.name, "release")
            

        keyboard.hook(on_key_event)
        
        print("Game sampling started.")
        
        while True:
            t0 = time.perf_counter()
            snapshot = gi.fetch_game_snapshot().to_array()
            actions = self.input_buffer.next_frame()
            self.snapshot_buffer.append(snapshot)
            self.actions_buffer.append(actions)
            # print(snapshot)
            # if (actions !=[ [0, 0, 0, 0], [0, 0, 0, 0]]):
            #     print(actions)
            
            self.metadata["frame_count"] += 1
            self.metadata["frame_in_file"] += 1
            
            if snapshot[11] < 440 or snapshot[1] > 5370:
                print("Game over!")
                self.metadata["game_duration"] = time.perf_counter() - self.metadata["start_time"]
                self.metadata["winner"] = "right" if snapshot[11] < 440 else "left"
                filename = f"{self.directory}/sample_{self.metadata['frame_count']}.npz"
                self.save_samples(filename)
                print(f"Saved {filename}, {self.metadata['frame_count']} frames sampled.")
                break
            
            if self.metadata["frame_count"] % self.frame_per_file == 0:
                filename = f"{self.directory}/sample_{self.metadata['frame_count']}.npz"
                self.save_samples(filename)
                print(f"Saved {filename}, {self.metadata['frame_count']} frames sampled.")
                
                self.snapshot_buffer = []
                self.actions_buffer = []
                self.input_array = []
                
                self.metadata["frame_in_file"] = 0
            

            
            
            elapsed = time.perf_counter() - t0
            if elapsed < self.target_dt:
                time.sleep(self.target_dt - elapsed)
                
                
def run_infos():
    print("------------------------")
    print("Merci de remplir les informations suivantes pour faciliter le traitement du dataset :")
    print("------------------------")
    author = input("Nom de l'auteur : ")
    note = input("Note sur 10 de la qualité de la session de jeu (1 = très mauvaise, 10 = excellente) : ")
    autres = input("Autres informations (facultatif) : ")
    print("------------------------")
    
    return {
        "author": author,
        "note": note,
        "autres": autres
    } 
           

    
    
if __name__ == "__main__":
    sampler = GameSampler(sample_interval=1/60, frame_per_file=1000)
    sampler.sample()
    sampler.write_metadata(run_infos())