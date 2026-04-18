import torch
import torch.nn as nn
import torch.nn.functional as F


class TripletLoss(nn.Module):
    def __init__(self, margin = 0.3):
        super().__init__()
        self.margin = margin
    
    def forward(self, anchor, positive, negative):
        anchor = F.normalize(anchor, dim=1)  
        positive = F.normalize(positive, dim =1)
        negative = F.normalize(negative, dim =1)

        pos_sim = (anchor*positive).sum(dim=1)  #cosine similariy
        neg_sim = (anchor*negative).sum(dim=1)

        #caluclate the distance
        pos_dis = 1-pos_sim
        neg_dis = 1- neg_sim

        loss = torch.relu(pos_dis -neg_dis + self.margin)

        return loss.mean()