import game_interface.game_interface as gi
import numpy as np
import time
import keyboard
import os
from datetime import datetime

class InputBuffer:
    def __init__(self):
        self.pending_inputs = []
        self.frame_buffer = []
        self.inputs = {
            "z": 'r_up',
            "s": 'r_down',
            "q": 'r_left',
            "d": 'r_right',
            "w": 'r_attack',
            "x": 'r_jump',
            
            "o": 'r_up',
            "l": 'r_down',
            "k": 'r_left',
            "m": 'r_right',
            "u": 'r_attack',
            "y": 'r_jump',
        }

    def update_actions(self, actions, key) -> list[list[int]]:
        if key in self.inputs:
            action = self.inputs[key]
            if action == 'r_right':
                actions[0][0] = 1
            elif action == 'r_left':
                actions[0][0] = -1
            elif action == 'r_up':
                actions[0][3] = 1
            elif action == 'r_down':
                actions[0][3] = -1
            elif action == 'r_jump':
                actions[0][1] = 1
            elif action == 'r_attack':
                actions[0][2] = 1
                
            elif action == 'l_right':
                actions[1][0] = 1
            elif action == 'l_left':
                actions[1][0] = -1
            elif action == 'l_up':
                actions[1][3] = 1
            elif action == 'l_down':
                actions[1][3] = -1
            elif action == 'l_jump':
                actions[1][1] = 1
            elif action == 'l_attack':
                actions[1][2] = 1

        return actions

    def next_frame(self):
        
        actions = [[0,0,0,0], [0,0,0,0]]
        
        for input_event in self.frame_buffer:
            if input_event["type"] == "press":
                self.pending_inputs.append(input_event["key"])
            elif input_event["type"] == "release":
                if input_event["key"] in self.pending_inputs:
                    actions = self.update_actions(actions, input_event["key"])
                    self.pending_inputs.remove(input_event["key"])
        
        for key in self.pending_inputs:
            actions = self.update_actions(actions, key)
            
        self.frame_buffer = []
        
        return actions

    def add_input(self, key: str, event_type: str):
        self.frame_buffer.append({ "t": time.perf_counter(), "key": key, "type": event_type })

class GameSampler:
    def __init__(self, sample_interval=0.1, frame_per_file=1000):
        gi.init_game_interface()
        self.snapshot_buffer = []
        self.actions_buffer = []
        self.input_buffer = InputBuffer()
        self.input_array = []
        self.sample_interval = sample_interval
        self.frame_per_file = frame_per_file
        
        self.metadata = {
            "version": "1.0",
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
            raise Warning(f"Frame count does not match the length of snapshot or actions buffer : {self.metadata['frame_in_file']} != {len(self.snapshot_buffer)} or {len(self.actions_buffer)}")
        
        np.savez_compressed(filename, metadata=self.metadata, snapshot_buffer=self.snapshot_buffer, actions_buffer=self.actions_buffer, input_array=self.input_array)

    def init_directory(self):
        directory = f"data/samples/{self.metadata['session_id']}"
        os.makedirs(directory, exist_ok=True)
        return directory
        
    def sample(self):
        """Main sampling loop."""
        def on_key_event(event : keyboard.KeyboardEvent):
            event.event_type
            if event.event_type == 'down':
                self.input_array.append({ "t": time.perf_counter(), "key": event.name, "type": "press" })
                
                print(f"Key pressed: {event.name}")
                self.input_buffer.add_input(event.name, "press")
                
            if event.event_type == 'up':
                self.input_array.append({ "t": time.perf_counter(), "key": event.name, "type": "release" })
                
                print(f"Key released: {event.name}")
                self.input_buffer.add_input(event.name, "release")
            

        keyboard.hook(on_key_event)
        
        print("Game sampling started.")
        
        while True:
            snapshot = gi.fetch_game_snapshot().to_array()
            actions = self.input_buffer.next_frame()
            self.snapshot_buffer.append(snapshot)
            self.actions_buffer.append(actions)
            print(snapshot)
            print(actions)  
            
            self.metadata["frame_count"] += 1
            self.metadata["frame_in_file"] += 1
            
            if self.metadata["frame_count"] % self.frame_per_file == 0:
                filename = f"{self.directory}/sample_{self.metadata['frame_count']}.npz"
                self.save_samples(filename)
                print(f"Saved {filename}, {self.metadata['frame_count']} frames sampled.")
                
                self.snapshot_buffer = []
                self.actions_buffer = []
                self.input_array = []
                
                self.metadata["frame_in_file"] = 0
            time.sleep(self.sample_interval)
        
    
    
if __name__ == "__main__":
    sampler = GameSampler(sample_interval=0.1, frame_per_file=1000)
    sampler.sample()