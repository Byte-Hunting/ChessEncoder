import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
import random



class PuzzleTripletDataset(Dataset):

    def __init__(self, tensor_path, data_path):

        self.df = pd.read_parquet(data_path)
        self.N = len(self.df)

        self.tensors = np.memmap(
            tensor_path,
            dtype= "float32",
            mode= "r",
            shape= (self.N, 18,8,8)
        )
    

        # build theme index
        self.theme_index = {}

        for idx, row in self.df.iterrows():
            for theme in row["themes"]:
                self.theme_index.setdefault(theme, []).append(idx)



    def __len__(self):
        return len(self.df)


    def sample_positive(self, anchor_idx):

        themes = self.df.iloc[anchor_idx]["themes"]
        theme = random.choice(themes)

        candidates = self.theme_index[theme]

        pos_idx = anchor_idx

        while pos_idx == anchor_idx:
            pos_idx = random.choice(candidates)

        return pos_idx
    

    def sample_negative(self, anchor_idx):

        anchor_themes = set(self.df.iloc[anchor_idx]["themes"])

        neg_idx = anchor_idx

        while True:
            neg_idx = random.randint(0, len(self.df)-1)

            neg_themes = set(self.df.iloc[neg_idx]["themes"])

            if anchor_themes.isdisjoint(neg_themes):
                break

        return neg_idx
    
    
    def __getitem__(self, idx):

        pos_idx = self.sample_positive(idx)
        neg_idx = self.sample_negative(idx)

        anchor_tensor = torch.from_numpy(self.tensors[idx])
        pos_tensor = torch.from_numpy(self.tensors[pos_idx])
        neg_tensor = torch.from_numpy(self.tensors[neg_idx])

        return anchor_tensor, pos_tensor, neg_tensor