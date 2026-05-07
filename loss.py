import torch
import torch.nn as nn
import torch.nn.functional as F


class TripletLoss(nn.Module):
    def __init__(self, margin=0.3):
        super().__init__()
        self.margin = margin
    
    def forward(self, anchor, positive, negative):
        anchor = F.normalize(anchor, dim=1, eps=1e-6)
        positive = F.normalize(positive, dim=1, eps=1e-6)
        negative = F.normalize(negative, dim=1, eps=1e-6)

        pos_sim = (anchor * positive).sum(dim=1)
        neg_sim = (anchor * negative).sum(dim=1)

        pos_dis = 1 - pos_sim
        neg_dis = 1 - neg_sim

        loss = torch.relu(pos_dis - neg_dis + self.margin)

        return loss.mean()


class BatchHardTripletLoss(nn.Module):
    def __init__(self, margin=0.3):
        super().__init__()
        self.margin = margin

    def forward(self, embeddings, positive_mask, negative_mask):
        embeddings = F.normalize(embeddings, dim=1, eps=1e-6)
        positive_mask = positive_mask.bool()
        negative_mask = negative_mask.bool()

        similarity = embeddings @ embeddings.T
        distance = (1.0 - similarity).clamp_min(0.0)

        has_positive = positive_mask.any(dim=1)
        has_negative = negative_mask.any(dim=1)
        valid_rows = has_positive & has_negative
        if not valid_rows.any():
            return embeddings.sum() * 0.0

        hardest_positive = distance.masked_fill(~positive_mask, -1.0).max(dim=1).values
        hardest_negative = distance.masked_fill(~negative_mask, 3.0).min(dim=1).values
        loss = F.relu(hardest_positive - hardest_negative + self.margin)

        return loss[valid_rows].mean()
