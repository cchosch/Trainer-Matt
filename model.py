import torch
import torch.nn as nn
from encode import encode

class Policy(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.body = nn.Linear(9, hidden)
        self.which_head = nn.Linear(hidden, 5)
        self.where_head = nn.Linear(hidden, 18*32)

    def forward(self, glob):
        h = torch.relu(self.body(glob))
        return self.which_head(h), self.where_head(h)

