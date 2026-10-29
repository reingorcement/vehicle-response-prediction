import torch
from torch.nn.utils import spectral_norm
import numpy as np
import torch.nn.functional as F
from .pytorch_utils import get_activate_function


class SACPolicyNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim, action_bound, activate_func: str = "gelu"):
        super(SACPolicyNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.mu = torch.nn.Linear(hidden_dim, action_dim)
        self.log_std = torch.nn.Linear(hidden_dim, action_dim)
        self.action_bound = action_bound
        self.activate_func = get_activate_function(activate_func)

    def forward(self, x):
        # We need the state vector
        x = x.reshape(x.shape[0], -1)
        x = self.activate_func(self.fc1(x))
        x = self.activate_func(self.fc2(x))
        mu = self.mu(x)
        log_std = self.log_std(x)
        log_std = torch.clamp(log_std, -20, 2)
        std = torch.exp(log_std)
        dist = torch.distributions.Normal(mu, std)
        normal_sample = dist.rsample()  # rsample()是重参数化采样
        log_prob = dist.log_prob(normal_sample).sum(dim=1, keepdim=True)
        log_prob -= (2 * (np.log(2) - normal_sample - F.softplus(-2 * normal_sample))).sum(dim=1, keepdim=True)
        action = torch.tanh(normal_sample)
        action = action * self.action_bound
        return action, log_prob

    def evaluate(self, x):
        """
        测试/评估阶段：确定性策略，直接使用均值动作，不采样
        """
        x = x.reshape(x.shape[0], -1)
        x = self.activate_func(self.fc1(x))
        x = self.activate_func(self.fc2(x))
        mu = self.mu(x)
        # 测试阶段：不使用std，直接tanh压缩均值
        action = torch.tanh(mu) * self.action_bound
        
        # 测试时不需要log_prob，返回None或0
        return action, None

    def get_dist_params(self, x):
        """
        获取分布参数(mu, log_std)，用于计算KL散度等
        """
        x = x.reshape(x.shape[0], -1)
        x = self.activate_func(self.fc1(x))
        x = self.activate_func(self.fc2(x))
        mu = self.mu(x)
        log_std = self.log_std(x)
        log_std = torch.clamp(log_std, -20, 2)
        return mu, log_std


class SN_SACPolicyNet(SACPolicyNet):
    """
    带谱归一化的SAC策略网络,
    激活函数建议选择leaky_relu或者relu
    """
    def __init__(self, state_dim, hidden_dim, action_dim, action_bound, activate_func: str = "leaky_relu", use_global_lipschitz: bool = False):
        super(SN_SACPolicyNet, self).__init__(state_dim, hidden_dim, action_dim, action_bound, activate_func)
        if use_global_lipschitz:
            self.fc1 = spectral_norm(self.fc1)
            self.mu = spectral_norm(self.mu)
            self.log_std = spectral_norm(self.log_std)
        self.fc2 = spectral_norm(self.fc2)