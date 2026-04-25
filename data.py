import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

class STDataset(Dataset):
    def __init__(self, pyg_paths):
        self.pyg_paths = pyg_paths
            
    def __getitem__(self, idx):
        obs = torch.load(self.pyg_paths[idx])
        
        data_dict = {
            "sample": obs["sample"],
            "spot_names": obs["spot_names"],
            "x": obs["x"],
            # "x_scaled": obs["x_scaled"],
            "edge_index": obs["edge_index"],
            "edge_wt": obs["edge_wt"],
            "coords": obs["coords"],
            "y": obs["y"],
        }
        
        # Add ground truth if available (for simulation data)
        if "ground_truth" in obs:
            data_dict["ground_truth"] = obs["ground_truth"]
        
        return Data(**data_dict)

    def __len__(self):
        # returns the size of the dataset
        return len(self.pyg_paths)