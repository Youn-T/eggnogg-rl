import torch
import torch.nn.functional as F
import numpy as np

def normalize_obs(obs: torch.Tensor):
    """Normalise les observations pour l'entraînement."""
    obs = obs.clone()
    
    mean, std = obs.mean(), obs.std()
    normalized_obs = (obs - mean) / std
    
    # Column-wise min-max normalization
    # data = obs.detach().cpu().numpy()
    # normalized = (data - np.min(data, axis=1, keepdims=True)) / (np.max(data, axis=1, keepdims=True) - np.min(data, axis=1, keepdims=True))   
    # obs = torch.tensor(normalized, dtype=torch.float32)

    return normalized_obs