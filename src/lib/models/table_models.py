import torch
import torch.nn as nn
import torch.nn.functional as F


class mlp(nn.Module):
    def __init__(
        self, input, latent_space=8, n_hidden_layers=0, dropout_prob=0, n_classes=400
    ):
        super(mlp, self).__init__()
        self.to_latent = nn.Linear(input, latent_space)
        self.norm = nn.LayerNorm(latent_space)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout_prob)

        self.hidden_layers = nn.ModuleList()
        if n_hidden_layers == 0:
            self.hidden_layers.append(nn.Identity())
        elif n_hidden_layers > 0:
            for i in range(n_hidden_layers):
                self.hidden_layers.append(nn.Linear(latent_space, latent_space))
                self.hidden_layers.append(nn.LayerNorm(latent_space))
                self.hidden_layers.append(nn.ReLU())
                self.hidden_layers.append(nn.Dropout(dropout_prob))
        else:
            raise ValueError("n_hidden_layers must be >= 0")

        self.out = nn.Linear(latent_space, n_classes)

    def forward(self, x):
        x = self.to_latent(x)
        x = self.norm(x)
        x = self.activation(x)
        x = self.dropout(x)

        for layer in self.hidden_layers:
            x = layer(x)

        x = self.out(x)
        return x
