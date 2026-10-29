import torch
import torch.nn as nn

from .pytorch_utils import get_activate_function


class LatentStateDecoder(nn.Module):
    def __init__(
        self,
        latent_dim,
        output_dim,
        hidden_dim=256,
        activate_func="gelu",
        log_sigma_min=-5.0,
        log_sigma_max=2.0,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.output_dim = int(output_dim)
        self.hidden_dim = int(hidden_dim)
        self.log_sigma_min = float(log_sigma_min)
        self.log_sigma_max = float(log_sigma_max)

        activation = get_activate_function(activate_func)
        self.backbone = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim),
            activation,
            nn.Linear(self.hidden_dim, self.hidden_dim),
            activation,
        )
        self.mean_head = nn.Linear(self.hidden_dim, self.output_dim)
        self.log_sigma_head = nn.Linear(self.hidden_dim, self.output_dim)

    def forward(self, latent):
        if latent.dim() != 2:
            raise ValueError(f"latent must be 2D (B, D), got shape={tuple(latent.shape)}")
        if latent.shape[-1] != self.latent_dim:
            raise ValueError(
                f"latent_dim mismatch: got {latent.shape[-1]}, expected {self.latent_dim}"
            )

        features = self.backbone(latent)
        mean = self.mean_head(features)
        log_sigma = self.log_sigma_head(features).clamp(
            min=self.log_sigma_min,
            max=self.log_sigma_max,
        )
        sigma = torch.exp(log_sigma)
        return mean, log_sigma, sigma
