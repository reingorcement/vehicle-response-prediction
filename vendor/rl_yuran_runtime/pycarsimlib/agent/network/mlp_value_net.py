import torch
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from .pytorch_utils import get_activate_function


class QValueNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim, activate_func: str = "gelu"):
        super(QValueNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = torch.nn.Linear(hidden_dim, 1)
        self.activate_func = get_activate_function(activate_func)

    def forward(self, x, a):
        x = x.reshape(x.shape[0], -1)
        cat = torch.cat([x, a], dim=1)
        x = self.activate_func(self.fc1(cat))
        x = self.activate_func(self.fc2(x))
        x = self.activate_func(self.fc3(x))
        return self.fc_out(x)

        
class SN_QValueNet(QValueNet):
    """
    带谱归一化的Q值网络, 用于SAC算法中的Q值网络.
    """
    def __init__(self, state_dim, hidden_dim, action_dim, activate_func: str = "gelu"):
        super(SN_QValueNet, self).__init__(state_dim, hidden_dim, action_dim, activate_func)
        self.fc1 = spectral_norm(self.fc1)
        self.fc2 = spectral_norm(self.fc2)
        self.fc3 = spectral_norm(self.fc3)
