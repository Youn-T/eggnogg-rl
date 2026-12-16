"""
    Snapshot format (75 floats):
    [0]   : timestamp (float)
    [1-10]: left player state (PlayerState)
    [11-20]: right player state (PlayerState)
    [21-72]: world swords (13 swords * 4 floats each)
    [73]  : direction (float)
    [75]  : room (int)
    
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

import torch
import torch.nn.functional as F
import numpy as np
import os
import json

dataset = np.array([])

def flatten_dataset(dataset):
    flattened_data = {"snapshot_buffer": np.empty((0, 75)), "actions_buffer": np.empty((0, 2, 4)), "metadata": np.empty((0, 2)), "weights": np.empty((0, 1))}
    for data in dataset:
        flattened_data["snapshot_buffer"] = np.concatenate((flattened_data["snapshot_buffer"], data["snapshot_buffer"]))
        flattened_data["actions_buffer"] = np.concatenate((flattened_data["actions_buffer"], data["actions_buffer"]))
        flattened_data["metadata"] = np.concatenate((flattened_data["metadata"], data["metadata"]))
    return flattened_data

def data_loader(dir: str):
    global dataset
    for folder in os.listdir(dir):
        if os.path.isfile(os.path.join(dir, folder, "run_info.json")):
            metadata = json.load(open(os.path.join(dir, folder, "run_info.json"), "r"))
            meta = np.array([ 1 if metadata["winner"] == "left" else 0, int(metadata["note"]) ])
            data = {"snapshot_buffer": np.empty((0, 75)), "actions_buffer": np.empty((0, 2, 4)), "metadata": np.stack([meta] * metadata["frame_count"]), "weights": np.empty((0, 1))}
            
            for file in os.listdir(os.path.join(dir, folder)):
                    if file.endswith(".npz"):
                        file_data = np.load(os.path.join(dir, folder, file), allow_pickle=True)
                        data["snapshot_buffer"] = np.concatenate((data["snapshot_buffer"], file_data["snapshot_buffer"]))
                        data["actions_buffer"] = np.concatenate((data["actions_buffer"], file_data["actions_buffer"]))
                        # data["metadata"].update(file_data["metadata"])
            print(data)
            dataset = np.append(dataset, data)
            
    stats = get_stats()
    dataset = flatten_dataset(dataset)
    print(normalize_obs(dataset["snapshot_buffer"], stats)[:10])
    print("\n\n")
    dataset["snapshot_buffer"] = normalize_obs(dataset["snapshot_buffer"], stats)[:,1:] # exclude timestamp
    dataset["weights"] = weighten_obs(dataset["snapshot_buffer"], dataset["metadata"])
    
    return dataset

def clamp_health(a):
    return a if a <= 100 else 0

    
def get_stats():
    """"""
    global dataset
    data = flatten_dataset(dataset)
    print(data["snapshot_buffer"].shape)
    print(data["actions_buffer"].shape)
    print(data["metadata"])

    data= data["snapshot_buffer"]

    x_etendue = np.ptp(np.concatenate([data[:,1], data[:,11]]))
    y_etendue = np.ptp(np.concatenate([data[:,2], data[:,12]]))
    
    vx_etendue = np.ptp(np.concatenate([data[:,3], data[:,13]]))
    vy_etendue = np.ptp(np.concatenate([data[:,4], data[:,14]]))
    
    vx_sword = [ data[:,23 + i *4] for i in range(13) ]
    vy_sword = [ data[:,24 + i *4] for i in range(13) ]    
    
    vx_sword_etendue = np.ptp(np.concatenate([vx_sword]))
    vy_sword_etendue = np.ptp(np.concatenate([vy_sword]))
    
    
    y_sword_etendue = np.ptp(np.concatenate([data[:,7], data[:,17]]))
    print(np.max(np.concatenate([data[:, 5],data[:, 15]])))
    print(f"Etendues: \nx: {x_etendue}, y:{y_etendue}, vx: {vx_etendue}, vy: {vy_etendue}, y_sword: {y_sword_etendue}, vx_sword: {vx_sword_etendue}, vy_sword: {vy_sword_etendue}\n\n")
    print(f"Moyennes: \nx: {np.mean(np.concatenate([data[:,1], data[:,11]]))}, y:{np.mean(np.concatenate([data[:,2], data[:,12]]))}, vx: {np.mean(np.concatenate([data[:,3], data[:,13]]))}, vy: {np.mean(np.concatenate([data[:,4], data[:,14]]))}, y_sword: {np.mean(np.concatenate([data[:,7], data[:,17]]))}\n\n")
    return {"x": x_etendue, "y": y_etendue, "vx": vx_etendue, "vy": vy_etendue, "y_sword": y_sword_etendue, "vx_sword": vx_sword_etendue, "vy_sword": vy_sword_etendue}

def normalize_obs(obs: np.array, ptp): # TODO NORMALIZE HEALTH
    obs[:, 1] /= ptp["x"]
    obs[:, 11] /= ptp["x"]

    obs[:, 2] /= ptp["y"]
    obs[:, 12] /= ptp["y"]  


    obs[:, 3] /= ptp["vx"]
    obs[:, 13] /= ptp["vx"]
    
    obs[:, 4] /= ptp["vy"]
    obs[:, 14] /= ptp["vy"]
    
    obs[:, 7] /= ptp["y_sword"]
    obs[:, 17] /= ptp["y_sword"]
    
    obs[:, 5] = np.vectorize(clamp_health)(obs[:, 5]) / 100
    obs[:, 15] = np.vectorize(clamp_health)(obs[:, 15]) / 100
    obs[:, -1] /= 10

    for i in range(13):
        obs[:, 23 + i * 4] /= ptp["vx_sword"]
        obs[:, 24 + i * 4] /= ptp["vy_sword"]
        obs[:, 21 + i * 4] /= ptp["x"]
        obs[:, 22 + i * 4] /= ptp["y"]

    print(np.max(np.concatenate([obs[:, 5],obs[:, 15]])))


    print(f"Etendues: \n x: {np.ptp(np.concatenate([obs[:,1], obs[:,11]]))}, y:{np.ptp(np.concatenate([obs[:,2], obs[:,12]]))}, vx: {np.ptp(np.concatenate([obs[:,3], obs[:,13]]))}, vy: {np.ptp(np.concatenate([obs[:,4], obs[:,14]]))}, y_sword: {np.ptp(np.concatenate([obs[:,7], obs[:,17]]))}, vx_sword: {np.ptp(np.concatenate([obs[:,23], obs[:,27], obs[:,31], obs[:,35]]))}, vy_sword: {np.ptp(np.concatenate([obs[:,24], obs[:,28], obs[:,32], obs[:,36]]))}\n\n")

    print(f"Moyennes: \nx: {np.mean(np.concatenate([obs[:,1], obs[:,11]]))}, y:{np.mean(np.concatenate([obs[:,2], obs[:,12]]))}, vx: {np.mean(np.concatenate([obs[:,3], obs[:,13]]))}, vy: {np.mean(np.concatenate([obs[:,4], obs[:,14]]))}, y_sword: {np.mean(np.concatenate([obs[:,7], obs[:,17]]))}\n\n")

    print(obs[:10])
    print("\n\n")

    return obs

NOTES_CENTER = 7 # Définis le niveau d'exigence pour les notes. Les notes au dessus de 7 augmenteront le poids appliqué aux échantillons, tandis que les notes en dessous de 7 le diminueront.
NOTES_WEIGHT = 0.2 # Définis l'importance de la note dans le calcul des poids.
KILL_FRAMESTACK = 120 # 2 secondes de jeu : toutes les frames pendant deux secondes avant la mort d'un joueur seront pondérées pour donner plus d'importance à ces échantillons.

def weight_function(sample:np.array, metadata:np.array, health_stack:np.array):
    """
    Weight function for the samples based on the metadata.
    """
    # Example weight function based on the winner and note
    winner = metadata[0]
    note = metadata[1]
    
    weight = 1.0
    
    weight *= 0.7 if winner == 1 else 1.3  # Favor left player wins
    
    weight *= 1.0 + (note -  NOTES_CENTER / 10.0) * NOTES_WEIGHT
    
    life_l, life_r = sample[5], sample[15]
    
    if life_l == 0 or life_r == 0:
        weight *= 0.1 # the sample gives less information if one of the players is dead
        
    if np.any(health_stack[:, 0] == 0):
        weight *= 0.25 # the left player will die in the next frames, so it is weighted less
        
    if np.any(health_stack[:, 1] == 0):
        weight *= 1.25 # the right player will die in the next frames, so it is weighted more
        
    return weight

def weighten_obs(obs: np.array, metadata: np.array):
    weights = np.zeros((obs.shape[0], 1))
    
    for i in range(obs.shape[0]):
        health_stack = obs[i:min(i + KILL_FRAMESTACK, obs.shape[0]), [5, 15]]
        weights[i] = weight_function(obs[i], metadata[i], health_stack)

    return weights

if __name__ == "__main__":
    data_loader("data/samples")
    stats = get_stats()
    normalize_obs(flatten_dataset(dataset)["snapshot_buffer"], stats)
    