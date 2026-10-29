import collections
import numpy as np
import random
import operator
from typing import Callable, List


class ReplayBuffer:
    """经验回放池"""

    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)  # 队列,先进先出

    # 将数据加入buffer
    def add(self, state, action, reward, next_state, terminated):
        self.buffer.append((state, action, reward, next_state, terminated))

    # 从buffer中采样数据,数量为batch_size
    def sample(self, batch_size):
        transitions = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, terminated = zip(*transitions)
        return np.array(state), action, reward, np.array(next_state), terminated

    def size(self):
        return len(self.buffer)

    def reset(self):
        self.buffer.clear()


class SegmentTree:
    """Segment tree implementation used by PER."""

    def __init__(self, capacity: int, operation: Callable, init_value: float):
        assert capacity > 0 and capacity & (capacity - 1) == 0, "capacity must be positive and a power of 2."
        self.capacity = capacity
        self.tree = [init_value for _ in range(2 * capacity)]
        self.operation = operation

    def _operate_helper(self, start: int, end: int, node: int, node_start: int, node_end: int) -> float:
        if start == node_start and end == node_end:
            return self.tree[node]
        mid = (node_start + node_end) // 2
        if end <= mid:
            return self._operate_helper(start, end, 2 * node, node_start, mid)
        if mid + 1 <= start:
            return self._operate_helper(start, end, 2 * node + 1, mid + 1, node_end)
        return self.operation(
            self._operate_helper(start, mid, 2 * node, node_start, mid),
            self._operate_helper(mid + 1, end, 2 * node + 1, mid + 1, node_end),
        )

    def operate(self, start: int = 0, end: int = 0) -> float:
        if end <= 0:
            end += self.capacity
        end -= 1
        return self._operate_helper(start, end, 1, 0, self.capacity - 1)

    def __setitem__(self, idx: int, val: float):
        idx += self.capacity
        self.tree[idx] = val
        idx //= 2
        while idx >= 1:
            self.tree[idx] = self.operation(self.tree[2 * idx], self.tree[2 * idx + 1])
            idx //= 2

    def __getitem__(self, idx: int) -> float:
        assert 0 <= idx < self.capacity
        return self.tree[self.capacity + idx]


class SumSegmentTree(SegmentTree):
    def __init__(self, capacity: int):
        super().__init__(capacity=capacity, operation=operator.add, init_value=0.0)

    def sum(self, start: int = 0, end: int = 0) -> float:
        return super().operate(start, end)

    def retrieve(self, upperbound: float) -> int:
        assert 0 <= upperbound <= self.sum() + 1e-5, f"upperbound: {upperbound}"
        idx = 1
        while idx < self.capacity:
            left = 2 * idx
            right = left + 1
            if self.tree[left] > upperbound:
                idx = left
            else:
                upperbound -= self.tree[left]
                idx = right
        return idx - self.capacity


class MinSegmentTree(SegmentTree):
    def __init__(self, capacity: int):
        super().__init__(capacity=capacity, operation=min, init_value=float("inf"))

    def min(self, start: int = 0, end: int = 0) -> float:
        return super().operate(start, end)


class PrioritizedReplayBuffer:
    """Prioritized Experience Replay buffer.

    Uses a fixed-size list with a circular write pointer so that segment-tree
    indices always correspond to the correct stored transition.

    NOTE: Do NOT inherit from ReplayBuffer (which uses collections.deque).
    A deque shifts all element indices when the oldest item is evicted,
    breaking the fixed-index assumption required by the segment trees.
    """

    def __init__(self, capacity: int, alpha: float = 0.6):
        assert alpha >= 0
        self.capacity = capacity
        self.alpha = alpha
        self.max_priority = 1.0
        self.tree_ptr = 0
        self._size = 0
        # Fixed-size list – positions never shift
        self.buffer = [None] * capacity

        tree_capacity = 1
        while tree_capacity < self.capacity:
            tree_capacity *= 2
        self._tree_capacity = tree_capacity

        self.sum_tree = SumSegmentTree(tree_capacity)
        self.min_tree = MinSegmentTree(tree_capacity)

    def add(self, state, action, reward, next_state, terminated):
        self.buffer[self.tree_ptr] = (state, action, reward, next_state, terminated)
        priority = self.max_priority ** self.alpha
        self.sum_tree[self.tree_ptr] = priority
        self.min_tree[self.tree_ptr] = priority
        self.tree_ptr = (self.tree_ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int, beta: float = 0.4):
        assert self._size >= batch_size
        assert beta > 0
        indices = self._sample_proportional(batch_size)

        states, actions, rewards, next_states, terminateds, weights = [], [], [], [], [], []
        for idx in indices:
            state, action, reward, next_state, terminated = self.buffer[idx]
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            next_states.append(next_state)
            terminateds.append(terminated)
            weights.append(self._calculate_weight(idx, beta))

        return (
            np.array(states),
            actions,
            rewards,
            np.array(next_states),
            terminateds,
            np.array(weights, dtype=np.float32),
            indices,
        )

    def update_priorities(self, indices: List[int], priorities: np.ndarray):
        assert len(indices) == len(priorities)
        for idx, priority in zip(indices, priorities):
            assert priority > 0
            assert 0 <= idx < self._size
            p = float(priority) ** self.alpha
            self.sum_tree[idx] = p
            self.min_tree[idx] = p
            self.max_priority = max(self.max_priority, float(priority))

    def _sample_proportional(self, batch_size: int) -> List[int]:
        indices = []
        p_total = self.sum_tree.sum(0, self._size)
        segment = p_total / batch_size
        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            upperbound = random.uniform(a, b)
            idx = self.sum_tree.retrieve(upperbound)
            # Clamp to valid range to guard against floating-point edge cases
            idx = min(idx, self._size - 1)
            indices.append(idx)
        return indices

    def _calculate_weight(self, idx: int, beta: float) -> float:
        total_p = self.sum_tree.sum(0, self._size)
        p_min = self.min_tree.min(0, self._size) / total_p
        max_weight = (p_min * self._size) ** (-beta)

        p_sample = self.sum_tree[idx] / total_p
        weight = (p_sample * self._size) ** (-beta)
        return weight / max_weight

    def size(self):
        return self._size

    def reset(self):
        self.buffer = [None] * self.capacity
        self._size = 0
        self.tree_ptr = 0
        self.max_priority = 1.0
        self.sum_tree = SumSegmentTree(self._tree_capacity)
        self.min_tree = MinSegmentTree(self._tree_capacity)


class TemporalReplayBuffer(ReplayBuffer):
    """时间经验回放池"""
    def __init__(self, capacity):
        super().__init__(capacity)

    def add(self, state, action, last_action, reward, next_state, terminated):
        self.buffer.append((state, action, last_action, reward, next_state, terminated))

    def sample(self, batch_size):
        transitions = random.sample(self.buffer, batch_size)
        state, action, last_action, reward, next_state, terminated = zip(*transitions)
        return np.array(state), action, last_action, reward, np.array(next_state), terminated


class DAggerReplayBuffer:
    """DAgger经验回放池，存储(H, o_t, a_teacher, l_teacher)。"""

    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)

    def add(self, history, obs_t, teacher_action, teacher_latent):
        self.buffer.append((history, obs_t, teacher_action, teacher_latent))

    def sample(self, batch_size):
        transitions = random.sample(self.buffer, batch_size)
        histories, obs_t, teacher_actions, teacher_latents = zip(*transitions)
        return {
            "histories": np.array(histories),
            "obs_t": np.array(obs_t),
            "teacher_actions": np.array(teacher_actions),
            "teacher_latents": np.array(teacher_latents),
        }

    def size(self):
        return len(self.buffer)

    def reset(self):
        self.buffer.clear()


class DictReplayBuffer:
    """Replay buffer for transitions stored as dictionaries with fixed keys."""

    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)

    def add(self, transition):
        self.buffer.append(dict(transition))

    def sample(self, batch_size):
        transitions = random.sample(self.buffer, batch_size)
        keys = transitions[0].keys()
        batch = {}
        for key in keys:
            batch[key] = np.array([transition[key] for transition in transitions])
        return batch

    def size(self):
        return len(self.buffer)

    def reset(self):
        self.buffer.clear()


class PrioritizedDictReplayBuffer:
    """PER buffer variant for dictionary-based transitions."""

    def __init__(self, capacity: int, alpha: float = 0.6):
        assert alpha >= 0
        self.capacity = capacity
        self.alpha = alpha
        self.max_priority = 1.0
        self.tree_ptr = 0
        self._size = 0
        self.buffer = [None] * capacity

        tree_capacity = 1
        while tree_capacity < self.capacity:
            tree_capacity *= 2
        self._tree_capacity = tree_capacity

        self.sum_tree = SumSegmentTree(tree_capacity)
        self.min_tree = MinSegmentTree(tree_capacity)

    def add(self, transition):
        self.buffer[self.tree_ptr] = dict(transition)
        priority = self.max_priority ** self.alpha
        self.sum_tree[self.tree_ptr] = priority
        self.min_tree[self.tree_ptr] = priority
        self.tree_ptr = (self.tree_ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int, beta: float = 0.4):
        assert self._size >= batch_size
        assert beta > 0
        indices = self._sample_proportional(batch_size)

        transitions = [self.buffer[idx] for idx in indices]
        keys = transitions[0].keys()
        batch = {}
        for key in keys:
            batch[key] = np.array([transition[key] for transition in transitions])
        batch["weights"] = np.array([self._calculate_weight(idx, beta) for idx in indices], dtype=np.float32)
        batch["indices"] = indices
        return batch

    def update_priorities(self, indices: List[int], priorities: np.ndarray):
        assert len(indices) == len(priorities)
        for idx, priority in zip(indices, priorities):
            assert priority > 0
            assert 0 <= idx < self._size
            p = float(priority) ** self.alpha
            self.sum_tree[idx] = p
            self.min_tree[idx] = p
            self.max_priority = max(self.max_priority, float(priority))

    def _sample_proportional(self, batch_size: int) -> List[int]:
        indices = []
        p_total = self.sum_tree.sum(0, self._size)
        segment = p_total / batch_size
        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            upperbound = random.uniform(a, b)
            idx = self.sum_tree.retrieve(upperbound)
            idx = min(idx, self._size - 1)
            indices.append(idx)
        return indices

    def _calculate_weight(self, idx: int, beta: float) -> float:
        total_p = self.sum_tree.sum(0, self._size)
        p_min = self.min_tree.min(0, self._size) / total_p
        max_weight = (p_min * self._size) ** (-beta)

        p_sample = self.sum_tree[idx] / total_p
        weight = (p_sample * self._size) ** (-beta)
        return weight / max_weight

    def size(self):
        return self._size

    def reset(self):
        self.buffer = [None] * self.capacity
        self._size = 0
        self.tree_ptr = 0
        self.max_priority = 1.0
        self.sum_tree = SumSegmentTree(self._tree_capacity)
        self.min_tree = MinSegmentTree(self._tree_capacity)
