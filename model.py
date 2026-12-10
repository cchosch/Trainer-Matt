import torch
import torch.nn as nn

class Policy(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.card_emb = nn.Embedding(144, 16, padding_idx=0)
        self.unit_emb = nn.Embedding(243, 16, padding_idx=0)
        self.unit_layer = nn.Linear(16 + 5, hidden)
        self.body = nn.Sequential(
            nn.Linear(9 + hidden + 64 + 16, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.which_head = nn.Linear(hidden, 5)
        self.where_head = nn.Linear(hidden, 18*32)

    def forward(self, glob, units, unit_ids, hand_ids, next_card_id):
        hand = self.card_emb(hand_ids)
        hand = hand.flatten(start_dim=1)
        nxt = self.card_emb(next_card_id)
        uid = self.unit_emb(unit_ids)
        u = torch.cat([uid, units], dim=-1)
        u = torch.relu(self.unit_layer(u))

        mask = (unit_ids != 0).float().unsqueeze(-1)
        count = mask.sum(dim=1).clamp(min=1)
        board = (u*mask).sum(dim=1) / count

        join = torch.cat([glob, board, hand, nxt], dim=-1)

        h = (self.body(join))
        return self.which_head(h), self.where_head(h)