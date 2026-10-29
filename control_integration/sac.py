"""SAC updates using rl_yuran's original actor, critics and replay buffer."""
import copy
import numpy as np
import torch
from torch.nn import functional as F


class PredictiveSAC:
    def __init__(self, state_dim, device="cpu", hidden_dim=256, actor_lr=3e-4,
                 critic_lr=1e-3, alpha_lr=3e-4, gamma=0.99, tau=0.005, capacity=300000,
                 action_dim=5):
        from pycarsimlib.agent.network.mlp_policy_net import SACPolicyNet
        from pycarsimlib.agent.network.mlp_value_net import QValueNet
        from pycarsimlib.agent.memory.replay_buffer import ReplayBuffer
        self.device = torch.device(device)
        if isinstance(action_dim, bool) or int(action_dim) != action_dim or action_dim < 1:
            raise ValueError("action_dim must be a positive integer")
        self.action_dim = int(action_dim)
        self.config = dict(state_dim=state_dim, hidden_dim=hidden_dim, actor_lr=actor_lr,
                           critic_lr=critic_lr, alpha_lr=alpha_lr, gamma=gamma, tau=tau, capacity=capacity)
        # Retain the legacy five-action checkpoint config; new action spaces are explicit.
        if self.action_dim != 5:
            self.config["action_dim"] = self.action_dim
        self.actor = SACPolicyNet(state_dim, hidden_dim, self.action_dim, 1.0, "gelu").to(self.device)
        self.q1 = QValueNet(state_dim, hidden_dim, self.action_dim, "gelu").to(self.device)
        self.q2 = QValueNet(state_dim, hidden_dim, self.action_dim, "gelu").to(self.device)
        self.target1, self.target2 = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        self.target1.requires_grad_(False)
        self.target2.requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.q1_opt = torch.optim.Adam(self.q1.parameters(), lr=critic_lr)
        self.q2_opt = torch.optim.Adam(self.q2.parameters(), lr=critic_lr)
        self.log_alpha = torch.tensor(np.log(0.01), dtype=torch.float32, device=self.device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=alpha_lr)
        self.gamma, self.tau, self.target_entropy = gamma, tau, -float(self.action_dim)
        self.buffer = ReplayBuffer(capacity)
        self.updates = 0

    @torch.no_grad()
    def action(self, state, deterministic=False):
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)[None]
        action, _ = self.actor.evaluate(state) if deterministic else self.actor(state)
        return action[0].cpu().numpy()

    @staticmethod
    def _optimize(loss, optimizer, parameters):
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite SAC loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()

    def update(self, batch_size):
        s, a, r, ns, terminated = self.buffer.sample(batch_size)
        def tensor(x):
            return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)
        s, a, ns = tensor(s), tensor(a), tensor(ns)
        r, terminated = tensor(r).reshape(-1, 1), tensor(terminated).reshape(-1, 1)
        with torch.no_grad():
            next_action, next_logp = self.actor(ns)
            next_value = torch.minimum(self.target1(ns, next_action), self.target2(ns, next_action))
            next_value -= self.log_alpha.exp() * next_logp
            target = r + self.gamma * (1 - terminated) * next_value
        loss1, loss2 = F.mse_loss(self.q1(s, a), target), F.mse_loss(self.q2(s, a), target)
        self._optimize(loss1, self.q1_opt, self.q1.parameters())
        self._optimize(loss2, self.q2_opt, self.q2.parameters())
        self.q1.requires_grad_(False)
        self.q2.requires_grad_(False)
        try:
            action, logp = self.actor(s)
            value = torch.minimum(self.q1(s, action), self.q2(s, action))
            actor_loss = (self.log_alpha.exp().detach() * logp - value).mean()
            self._optimize(actor_loss, self.actor_opt, self.actor.parameters())
        finally:
            self.q1.requires_grad_(True)
            self.q2.requires_grad_(True)
        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self._optimize(alpha_loss, self.alpha_opt, [self.log_alpha])
        with torch.no_grad():
            for source, target_net in ((self.q1, self.target1), (self.q2, self.target2)):
                for current, target_p in zip(source.parameters(), target_net.parameters()):
                    target_p.lerp_(current, self.tau)
        self.updates += 1
        return dict(critic1_loss=float(loss1.detach()), critic2_loss=float(loss2.detach()),
                    actor_loss=float(actor_loss.detach()), alpha=float(self.log_alpha.exp().detach()))

    def state_dict(self):
        names = ("actor", "q1", "q2", "target1", "target2", "actor_opt", "q1_opt", "q2_opt", "alpha_opt")
        state = {name: getattr(self, name).state_dict() for name in names}
        state.update(log_alpha=self.log_alpha.detach().clone(), config=self.config, updates=self.updates)
        return state

    def load_state_dict(self, state):
        if state["config"] != self.config:
            raise ValueError("SAC checkpoint configuration mismatch")
        for name in ("actor", "q1", "q2", "target1", "target2", "actor_opt", "q1_opt", "q2_opt", "alpha_opt"):
            getattr(self, name).load_state_dict(state[name])
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"])
        self.updates = state["updates"]
