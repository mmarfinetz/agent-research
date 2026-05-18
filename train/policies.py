from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from envs.viability_world import ACTION_NAMES, ViabilityWorldMinimal


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))


def _softmax_backward(probs: np.ndarray, grad_probs: np.ndarray) -> np.ndarray:
    dot = np.sum(grad_probs * probs, axis=1, keepdims=True)
    return probs * (grad_probs - dot)


@dataclass
class PolicyStep:
    actions: np.ndarray
    log_probs: np.ndarray
    values: np.ndarray
    entropy: np.ndarray
    probs: np.ndarray
    deterministic_actions: np.ndarray


SHARE_DUAL_MODES = {"share_dual_trigger", "share_context_dual_trigger", "share_context_split_trigger"}
SHARE_CONTEXT_MODES = {
    "share_context_trigger",
    "share_context_joint_trigger",
    "share_context_dual_trigger",
    "share_context_split_trigger",
}
SHARE_OTHER_CONTEXT_MODES = {"share_context_joint_trigger", "share_context_split_trigger"}
SHARE_GATE_MODES = {"share_gate", "share_trigger", *SHARE_DUAL_MODES, *SHARE_CONTEXT_MODES}
SHARE_TRIGGER_MODES = {"share_trigger", *SHARE_DUAL_MODES, *SHARE_CONTEXT_MODES}


class SimpleActorCriticPolicy:
    """Small shared actor-critic used in an IPPO-style training loop."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_size: int = 64,
        seed: int = 0,
        critic_obs_dim: Optional[int] = None,
        use_centralized_critic: bool = False,
        actor_mode: str = "flat",
        share_trigger_threshold: float = 0.5,
        share_gate_bias_init: float = 0.0,
        base_observation_dim: Optional[int] = None,
    ) -> None:
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.hidden_size = hidden_size
        self.use_centralized_critic = bool(use_centralized_critic)
        self.critic_obs_dim = int(critic_obs_dim or obs_dim)
        self.actor_mode = str(actor_mode)
        if self.actor_mode not in {"flat", *SHARE_GATE_MODES}:
            raise ValueError(f"Unsupported actor mode: {self.actor_mode}")
        if self.actor_mode in SHARE_GATE_MODES and action_dim <= 5:
            raise ValueError("share_gate actor mode requires a dedicated share action at index 5.")
        self.share_trigger_threshold = float(share_trigger_threshold)
        self.share_gate_bias_init = float(share_gate_bias_init)
        self.base_observation_dim = int(base_observation_dim or obs_dim)
        if self.obs_dim % self.base_observation_dim != 0:
            raise ValueError(
                f"Observation dim {self.obs_dim} must be divisible by base observation dim {self.base_observation_dim}."
            )
        self.observation_stack = max(1, self.obs_dim // self.base_observation_dim)
        self.share_context_dim = 12
        self.patch_width = 0
        self.patch_area = 0
        self.adjacent_indices = np.zeros(0, dtype=np.int64)
        if self.actor_mode in SHARE_CONTEXT_MODES:
            self.patch_width = self._infer_patch_width(self.base_observation_dim)
            self.patch_area = self.patch_width * self.patch_width
            self.adjacent_indices = self._build_adjacent_indices(self.patch_width)
        self.share_action_index = 5
        self.nonshare_action_indices = np.array(
            [idx for idx in range(action_dim) if idx != self.share_action_index],
            dtype=np.int64,
        )
        self.nonshare_action_lookup = np.full(action_dim, -1, dtype=np.int64)
        for mapped_idx, action_idx in enumerate(self.nonshare_action_indices):
            self.nonshare_action_lookup[action_idx] = mapped_idx
        self.rng = np.random.RandomState(seed)
        scale_1 = 1.0 / np.sqrt(max(1, obs_dim))
        scale_2 = 1.0 / np.sqrt(max(1, hidden_size))
        self.params: Dict[str, np.ndarray] = {
            "W1": self.rng.randn(obs_dim, hidden_size) * scale_1,
            "b1": np.zeros(hidden_size, dtype=np.float64),
        }
        if self.actor_mode in SHARE_GATE_MODES:
            self.params.update(
                {
                    "W_pi_other": self.rng.randn(hidden_size, action_dim - 1) * scale_2,
                    "b_pi_other": np.zeros(action_dim - 1, dtype=np.float64),
                    "W_share": self.rng.randn(hidden_size) * scale_2,
                    "b_share": np.array([self.share_gate_bias_init], dtype=np.float64),
                }
            )
            if self.actor_mode in SHARE_DUAL_MODES:
                self.params.update(
                    {
                        "W1_share": self.rng.randn(obs_dim, hidden_size) * scale_1,
                        "b1_share": np.zeros(hidden_size, dtype=np.float64),
                    }
                )
            if self.actor_mode in SHARE_CONTEXT_MODES:
                self.params["W_share_ctx"] = self.rng.randn(self.share_context_dim) * scale_2
            if self.actor_mode in SHARE_OTHER_CONTEXT_MODES:
                self.params["W_pi_other_ctx"] = self.rng.randn(self.share_context_dim, action_dim - 1) * scale_2
        else:
            self.params.update(
                {
                    "W_pi": self.rng.randn(hidden_size, action_dim) * scale_2,
                    "b_pi": np.zeros(action_dim, dtype=np.float64),
                }
            )
        if self.use_centralized_critic:
            critic_scale = 1.0 / np.sqrt(max(1, self.critic_obs_dim))
            self.params.update(
                {
                    "W1_critic": self.rng.randn(self.critic_obs_dim, hidden_size) * critic_scale,
                    "b1_critic": np.zeros(hidden_size, dtype=np.float64),
                    "W_v_critic": self.rng.randn(hidden_size) * scale_2,
                    "b_v_critic": np.zeros(1, dtype=np.float64),
                }
            )
        else:
            self.params.update(
                {
                    "W_v": self.rng.randn(hidden_size) * scale_2,
                    "b_v": np.zeros(1, dtype=np.float64),
                }
            )

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {name: value.copy() for name, value in self.params.items()}

    def load_state_dict(self, state_dict: Dict[str, np.ndarray]) -> None:
        for name in self.params:
            if name not in state_dict:
                continue
            loaded = np.array(state_dict[name], copy=True)
            if loaded.shape != self.params[name].shape:
                raise ValueError(
                    f"Shape mismatch for parameter {name}: expected {self.params[name].shape}, got {loaded.shape}"
                )
            self.params[name] = loaded

    @staticmethod
    def _infer_patch_width(base_observation_dim: int) -> int:
        spatial_dim = int(base_observation_dim) - 2
        if spatial_dim <= 0 or spatial_dim % 3 != 0:
            raise ValueError(f"Unsupported base observation dim for share context: {base_observation_dim}")
        patch_area = spatial_dim // 3
        patch_width = int(round(np.sqrt(patch_area)))
        if patch_width * patch_width != patch_area:
            raise ValueError(f"Share context expects square patches, got area {patch_area}")
        return patch_width

    @staticmethod
    def _build_adjacent_indices(patch_width: int) -> np.ndarray:
        center = patch_width // 2
        indices = []
        for dx, dy in [(-1, 0), (0, 1), (1, 0), (0, -1)]:
            x = center + dx
            y = center + dy
            if 0 <= x < patch_width and 0 <= y < patch_width:
                indices.append(x * patch_width + y)
        return np.array(indices, dtype=np.int64)

    def _extract_share_context(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float64)
        if obs.ndim == 1:
            obs = obs[None, :]
        current = obs[:, -self.base_observation_dim :]
        previous = current if self.observation_stack <= 1 else obs[:, -2 * self.base_observation_dim : -self.base_observation_dim]
        food_curr = current[:, : self.patch_area]
        live_curr = current[:, self.patch_area : 2 * self.patch_area]
        corpse_curr = current[:, 2 * self.patch_area : 3 * self.patch_area]
        food_prev = previous[:, : self.patch_area]
        live_prev = previous[:, self.patch_area : 2 * self.patch_area]
        adjacent_food_curr = np.sum(food_curr[:, self.adjacent_indices], axis=1) / max(1, self.adjacent_indices.size)
        adjacent_live_curr = np.sum(live_curr[:, self.adjacent_indices], axis=1) / max(1, self.adjacent_indices.size)
        adjacent_live_prev = np.sum(live_prev[:, self.adjacent_indices], axis=1) / max(1, self.adjacent_indices.size)
        visible_live_curr = np.sum(live_curr, axis=1) / max(1, self.patch_area)
        visible_live_prev = np.sum(live_prev, axis=1) / max(1, self.patch_area)
        visible_corpse_curr = np.sum(corpse_curr, axis=1) / max(1, self.patch_area)
        local_food_curr = np.mean(food_curr, axis=1)
        local_food_prev = np.mean(food_prev, axis=1)
        center_index = self.patch_area // 2
        center_food_curr = food_curr[:, center_index]
        context = np.stack(
            [
                current[:, -2],
                current[:, -1],
                visible_live_curr,
                adjacent_live_curr,
                visible_corpse_curr,
                adjacent_food_curr,
                local_food_curr,
                center_food_curr,
                adjacent_live_curr - adjacent_live_prev,
                visible_live_curr - visible_live_prev,
                local_food_curr - local_food_prev,
                np.minimum(adjacent_live_curr, adjacent_live_prev),
            ],
            axis=1,
        )
        return context

    def _actor_forward(self, obs: np.ndarray) -> Dict[str, np.ndarray]:
        obs = np.asarray(obs, dtype=np.float64)
        if obs.ndim == 1:
            obs = obs[None, :]
        hidden_linear = obs @ self.params["W1"] + self.params["b1"]
        hidden = np.tanh(hidden_linear)
        if self.actor_mode in SHARE_GATE_MODES:
            share_context = self._extract_share_context(obs) if self.actor_mode in SHARE_CONTEXT_MODES else None
            if self.actor_mode in SHARE_DUAL_MODES:
                share_hidden_linear = obs @ self.params["W1_share"] + self.params["b1_share"]
                share_hidden = np.tanh(share_hidden_linear)
            else:
                share_hidden_linear = hidden_linear
                share_hidden = hidden
            share_logits = share_hidden @ self.params["W_share"] + self.params["b_share"][0]
            if share_context is not None:
                share_logits = share_logits + share_context @ self.params["W_share_ctx"]
            share_probs = _sigmoid(share_logits)
            other_logits = hidden @ self.params["W_pi_other"] + self.params["b_pi_other"]
            if self.actor_mode in SHARE_OTHER_CONTEXT_MODES:
                other_logits = other_logits + share_context @ self.params["W_pi_other_ctx"]
            other_probs_cond = _softmax(other_logits)
            probs = np.zeros((hidden.shape[0], self.action_dim), dtype=np.float64)
            probs[:, self.share_action_index] = share_probs
            probs[:, self.nonshare_action_indices] = (1.0 - share_probs)[:, None] * other_probs_cond
            actor_specific = {
                "share_logits": share_logits,
                "share_probs": share_probs,
                "share_hidden_linear": share_hidden_linear,
                "share_hidden": share_hidden,
                "other_logits": other_logits,
                "other_probs_cond": other_probs_cond,
                "share_context": share_context,
            }
        else:
            logits = hidden @ self.params["W_pi"] + self.params["b_pi"]
            probs = _softmax(logits)
            actor_specific = {
                "logits": logits,
            }
        entropy = -np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0)), axis=1)
        output = {
            "obs": obs,
            "hidden_linear": hidden_linear,
            "hidden": hidden,
            "probs": probs,
            "entropy": entropy,
        }
        output.update(actor_specific)
        return output

    def _critic_forward(self, actor_hidden: np.ndarray, critic_obs: Optional[np.ndarray]) -> Dict[str, np.ndarray]:
        if not self.use_centralized_critic:
            values = actor_hidden @ self.params["W_v"] + self.params["b_v"][0]
            return {
                "critic_hidden_linear": None,
                "critic_hidden": actor_hidden,
                "values": values,
            }

        if critic_obs is None:
            batch_size = actor_hidden.shape[0]
            return {
                "critic_hidden_linear": None,
                "critic_hidden": np.zeros((batch_size, self.hidden_size), dtype=np.float64),
                "values": np.zeros(batch_size, dtype=np.float64),
            }

        critic_obs = np.asarray(critic_obs, dtype=np.float64)
        if critic_obs.ndim == 1:
            critic_obs = critic_obs[None, :]
        critic_hidden_linear = critic_obs @ self.params["W1_critic"] + self.params["b1_critic"]
        critic_hidden = np.tanh(critic_hidden_linear)
        values = critic_hidden @ self.params["W_v_critic"] + self.params["b_v_critic"][0]
        return {
            "critic_hidden_linear": critic_hidden_linear,
            "critic_hidden": critic_hidden,
            "values": values,
        }

    def forward(self, obs: np.ndarray, critic_obs: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        actor_forward = self._actor_forward(obs)
        critic_forward = self._critic_forward(actor_forward["hidden"], critic_obs=critic_obs)
        actor_forward.update(critic_forward)
        return actor_forward

    def _apply_action_mask(
        self,
        probs: np.ndarray,
        action_mask: Optional[np.ndarray],
    ) -> np.ndarray:
        probs = np.asarray(probs, dtype=np.float64)
        if action_mask is None:
            return probs.copy()
        mask = np.asarray(action_mask, dtype=np.float64)
        if mask.ndim == 1:
            mask = mask[None, :]
        masked = probs * mask
        row_sums = np.sum(masked, axis=1, keepdims=True)
        zero_rows = row_sums[:, 0] <= 1e-8
        if np.any(zero_rows):
            masked[zero_rows, :] = 0.0
            masked[zero_rows, 6] = 1.0
            row_sums = np.sum(masked, axis=1, keepdims=True)
        return masked / np.clip(row_sums, 1e-8, None)

    def _deterministic_actions_from_forward(
        self,
        forward: Dict[str, np.ndarray],
        action_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        masked_probs = self._apply_action_mask(forward["probs"], action_mask=action_mask)
        if self.actor_mode in SHARE_TRIGGER_MODES:
            chosen = self.nonshare_action_indices[np.argmax(forward["other_probs_cond"], axis=1)]
            chosen = chosen.astype(np.int64, copy=True)
            allow_share = np.ones(forward["share_probs"].shape[0], dtype=bool)
            if action_mask is not None:
                mask = np.asarray(action_mask, dtype=np.float64)
                if mask.ndim == 1:
                    mask = mask[None, :]
                allow_share = mask[:, self.share_action_index] > 0.0
            chosen[(forward["share_probs"] >= self.share_trigger_threshold) & allow_share] = self.share_action_index
            chosen_masked = np.array(chosen, copy=True)
            invalid = masked_probs[np.arange(masked_probs.shape[0]), chosen_masked] <= 0.0
            if np.any(invalid):
                chosen_masked[invalid] = np.argmax(masked_probs[invalid], axis=1)
            return chosen_masked
        return np.argmax(masked_probs, axis=1).astype(np.int64)

    def act(
        self,
        obs: np.ndarray,
        deterministic: bool = False,
        rng: Optional[np.random.RandomState] = None,
        critic_obs: Optional[np.ndarray] = None,
        action_mask: Optional[np.ndarray] = None,
    ) -> PolicyStep:
        rng = rng or self.rng
        forward = self.forward(obs, critic_obs=critic_obs)
        probs = self._apply_action_mask(forward["probs"], action_mask=action_mask)
        entropy = -np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0)), axis=1)
        deterministic_actions = self._deterministic_actions_from_forward(forward, action_mask=action_mask)
        actions = np.zeros(probs.shape[0], dtype=int)
        for idx in range(probs.shape[0]):
            if deterministic:
                actions[idx] = int(deterministic_actions[idx])
            else:
                actions[idx] = int(rng.choice(self.action_dim, p=probs[idx]))
        log_probs = np.log(np.clip(probs[np.arange(probs.shape[0]), actions], 1e-8, 1.0))
        return PolicyStep(
            actions=actions,
            log_probs=log_probs,
            values=forward["values"],
            entropy=entropy,
            probs=probs.copy(),
            deterministic_actions=deterministic_actions.copy(),
        )

    def action_probabilities(self, obs: np.ndarray) -> np.ndarray:
        return self.forward(obs)["probs"]

    def _resolve_trainable_param_names(self, trainable_param_group: Optional[str]) -> Optional[set[str]]:
        if trainable_param_group is None:
            return None
        group = str(trainable_param_group)
        if group in {"", "all"}:
            return None
        if group == "share_head_only":
            names = {"W_share", "b_share", "W_v", "b_v", "W1_critic", "b1_critic", "W_v_critic", "b_v_critic"}
            if self.actor_mode in SHARE_CONTEXT_MODES:
                names.add("W_share_ctx")
            if self.actor_mode in SHARE_DUAL_MODES:
                names.update({"W1_share", "b1_share"})
            return {name for name in names if name in self.params}
        if group == "share_branch_plus_trunk":
            names = {"W1", "b1", "W_share", "b_share", "W_v", "b_v", "W1_critic", "b1_critic", "W_v_critic", "b_v_critic"}
            if self.actor_mode in SHARE_CONTEXT_MODES:
                names.add("W_share_ctx")
            if self.actor_mode in SHARE_DUAL_MODES:
                names.update({"W1_share", "b1_share"})
            return {name for name in names if name in self.params}
        raise ValueError(f"Unsupported trainable param group: {trainable_param_group}")

    @staticmethod
    def _filter_grads(
        grads: Dict[str, np.ndarray],
        allowed_names: Optional[set[str]],
    ) -> Dict[str, np.ndarray]:
        if allowed_names is None:
            return grads
        return {name: grad for name, grad in grads.items() if name in allowed_names}

    def ppo_update(
        self,
        batch: Dict[str, np.ndarray],
        learning_rate: float,
        clip_ratio: float,
        value_coef: float,
        entropy_coef: float,
        ppo_epochs: int,
        minibatch_size: int,
        max_grad_norm: float,
        share_credit_aux_coef: float = 0.0,
        trainable_param_group: Optional[str] = None,
    ) -> Dict[str, float]:
        stats: List[Dict[str, float]] = []
        n = batch["obs"].shape[0]
        if n == 0:
            return {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "grad_norm": 0.0,
                "share_credit_loss": 0.0,
                "share_credit_samples": 0.0,
                "share_credit_positive_rate": 0.0,
            }

        allowed_names = self._resolve_trainable_param_names(trainable_param_group)
        for _ in range(ppo_epochs):
            order = self.rng.permutation(n)
            for start in range(0, n, minibatch_size):
                indices = order[start : start + minibatch_size]
                minibatch = {key: value[indices] for key, value in batch.items()}
                stats.append(
                    self._update_minibatch(
                        minibatch=minibatch,
                        learning_rate=learning_rate,
                        clip_ratio=clip_ratio,
                        value_coef=value_coef,
                        entropy_coef=entropy_coef,
                        max_grad_norm=max_grad_norm,
                        share_credit_aux_coef=share_credit_aux_coef,
                        trainable_param_group=trainable_param_group,
                    )
                )

        keys = stats[0].keys()
        return {key: float(np.mean([item[key] for item in stats])) for key in keys}

    def _actor_backward(self, forward: Dict[str, np.ndarray], grad_probs: np.ndarray) -> Dict[str, np.ndarray]:
        hidden = forward["hidden"]
        if self.actor_mode in SHARE_GATE_MODES:
            share_hidden = forward["share_hidden"]
            share_probs = forward["share_probs"]
            other_probs_cond = forward["other_probs_cond"]
            grad_share = grad_probs[:, self.share_action_index]
            grad_other = grad_probs[:, self.nonshare_action_indices]
            dloss_dshare_prob = grad_share - np.sum(grad_other * other_probs_cond, axis=1)
            dloss_dshare_logits = dloss_dshare_prob * share_probs * (1.0 - share_probs)
            grad_other_cond = (1.0 - share_probs)[:, None] * grad_other
            dloss_dother_logits = _softmax_backward(other_probs_cond, grad_other_cond)
            grads = {
                "W_share": share_hidden.T @ dloss_dshare_logits,
                "b_share": np.array([np.sum(dloss_dshare_logits)], dtype=np.float64),
                "W_pi_other": hidden.T @ dloss_dother_logits,
                "b_pi_other": np.sum(dloss_dother_logits, axis=0),
            }
            if self.actor_mode in SHARE_CONTEXT_MODES:
                grads["W_share_ctx"] = forward["share_context"].T @ dloss_dshare_logits
            if self.actor_mode in SHARE_OTHER_CONTEXT_MODES:
                grads["W_pi_other_ctx"] = forward["share_context"].T @ dloss_dother_logits
            if self.actor_mode in SHARE_DUAL_MODES:
                dh_share = dloss_dshare_logits[:, None] * self.params["W_share"][None, :]
                dz_share = dh_share * (1.0 - share_hidden ** 2)
                grads["W1_share"] = forward["obs"].T @ dz_share
                grads["b1_share"] = np.sum(dz_share, axis=0)
                dh = dloss_dother_logits @ self.params["W_pi_other"].T
            else:
                dh = (
                    dloss_dshare_logits[:, None] * self.params["W_share"][None, :]
                    + dloss_dother_logits @ self.params["W_pi_other"].T
                )
        else:
            probs = forward["probs"]
            dloss_dlogits = _softmax_backward(probs, grad_probs)
            grads = {
                "W_pi": hidden.T @ dloss_dlogits,
                "b_pi": np.sum(dloss_dlogits, axis=0),
            }
            dh = dloss_dlogits @ self.params["W_pi"].T
        dz1 = dh * (1.0 - hidden ** 2)
        grads["W1"] = forward["obs"].T @ dz1
        grads["b1"] = np.sum(dz1, axis=0)
        return grads

    def _share_trigger_behavior_clone_grads(
        self,
        forward: Dict[str, np.ndarray],
        actions: np.ndarray,
        normalized_weights: np.ndarray,
    ) -> Tuple[Dict[str, np.ndarray], float]:
        hidden = forward["hidden"]
        share_hidden = forward["share_hidden"]
        share_probs = forward["share_probs"]
        other_probs_cond = forward["other_probs_cond"]
        batch_size = actions.shape[0]
        dloss_dshare_logits = np.zeros(batch_size, dtype=np.float64)
        dloss_dother_logits = np.zeros_like(other_probs_cond)
        loss = 0.0

        share_mask = actions == self.share_action_index
        if np.any(share_mask):
            share_weights = normalized_weights[share_mask]
            selected_share_probs = np.clip(share_probs[share_mask], 1e-8, 1.0)
            dloss_dshare_prob = -share_weights / selected_share_probs
            dloss_dshare_logits[share_mask] = dloss_dshare_prob * selected_share_probs * (1.0 - selected_share_probs)
            loss -= float(np.sum(share_weights * np.log(selected_share_probs)))

        nonshare_mask = ~share_mask
        if np.any(nonshare_mask):
            mapped_actions = self.nonshare_action_lookup[actions[nonshare_mask]]
            if np.any(mapped_actions < 0):
                raise ValueError("Non-share teacher actions must map to the non-share branch.")
            nonshare_weights = normalized_weights[nonshare_mask]
            selected_other_probs = np.clip(
                other_probs_cond[nonshare_mask, mapped_actions],
                1e-8,
                1.0,
            )
            grad_other_cond = np.zeros((mapped_actions.shape[0], self.action_dim - 1), dtype=np.float64)
            grad_other_cond[np.arange(mapped_actions.shape[0]), mapped_actions] = -nonshare_weights / selected_other_probs
            dloss_dother_logits[nonshare_mask] = _softmax_backward(
                other_probs_cond[nonshare_mask],
                grad_other_cond,
            )
            loss -= float(np.sum(nonshare_weights * np.log(selected_other_probs)))

        grads = {
            "W_share": share_hidden.T @ dloss_dshare_logits,
            "b_share": np.array([np.sum(dloss_dshare_logits)], dtype=np.float64),
            "W_pi_other": hidden.T @ dloss_dother_logits,
            "b_pi_other": np.sum(dloss_dother_logits, axis=0),
        }
        if self.actor_mode in SHARE_CONTEXT_MODES:
            grads["W_share_ctx"] = forward["share_context"].T @ dloss_dshare_logits
        if self.actor_mode in SHARE_OTHER_CONTEXT_MODES:
            grads["W_pi_other_ctx"] = forward["share_context"].T @ dloss_dother_logits
        if self.actor_mode in SHARE_DUAL_MODES:
            dh_share = dloss_dshare_logits[:, None] * self.params["W_share"][None, :]
            dz_share = dh_share * (1.0 - share_hidden ** 2)
            grads["W1_share"] = forward["obs"].T @ dz_share
            grads["b1_share"] = np.sum(dz_share, axis=0)
            dh = dloss_dother_logits @ self.params["W_pi_other"].T
        else:
            dh = (
                dloss_dshare_logits[:, None] * self.params["W_share"][None, :]
                + dloss_dother_logits @ self.params["W_pi_other"].T
            )
        dz1 = dh * (1.0 - hidden ** 2)
        grads["W1"] = forward["obs"].T @ dz1
        grads["b1"] = np.sum(dz1, axis=0)
        return grads, loss

    def behavior_clone_update(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        learning_rate: float,
        epochs: int,
        minibatch_size: int,
        max_grad_norm: float,
        sample_weights: Optional[np.ndarray] = None,
        action_masks: Optional[np.ndarray] = None,
        share_gate_targets: Optional[np.ndarray] = None,
        trainable_param_group: Optional[str] = None,
    ) -> Dict[str, float]:
        obs = np.asarray(obs, dtype=np.float64)
        actions = np.asarray(actions, dtype=np.int64)
        sample_weights = np.asarray(sample_weights, dtype=np.float64) if sample_weights is not None else None
        action_masks = np.asarray(action_masks, dtype=np.float64) if action_masks is not None else None
        share_gate_targets = np.asarray(share_gate_targets, dtype=np.int64) if share_gate_targets is not None else None
        if obs.shape[0] == 0:
            return {"bc_loss": 0.0, "bc_accuracy": 0.0, "grad_norm": 0.0}

        stats: List[Dict[str, float]] = []
        allowed_names = self._resolve_trainable_param_names(trainable_param_group)
        for _ in range(epochs):
            order = self.rng.permutation(obs.shape[0])
            for start in range(0, obs.shape[0], minibatch_size):
                indices = order[start : start + minibatch_size]
                batch_obs = obs[indices]
                batch_actions = actions[indices]
                batch_weights = sample_weights[indices] if sample_weights is not None else None
                batch_masks = action_masks[indices] if action_masks is not None else None
                batch_share_targets = share_gate_targets[indices] if share_gate_targets is not None else None
                forward = self.forward(batch_obs)
                probs = self._apply_action_mask(forward["probs"], action_mask=batch_masks)
                batch_size = batch_obs.shape[0]
                if batch_weights is None:
                    normalized_weights = np.full(batch_size, 1.0 / batch_size, dtype=np.float64)
                else:
                    weight_sum = float(np.sum(batch_weights))
                    if weight_sum <= 0.0:
                        normalized_weights = np.full(batch_size, 1.0 / batch_size, dtype=np.float64)
                    else:
                        normalized_weights = batch_weights / weight_sum
                if self.actor_mode in SHARE_TRIGGER_MODES:
                    grads, loss = self._share_trigger_behavior_clone_grads(
                        forward=forward,
                        actions=batch_actions,
                        normalized_weights=normalized_weights,
                    )
                    if batch_share_targets is not None:
                        labeled = batch_share_targets >= 0
                        if np.any(labeled):
                            share_weights = normalized_weights[labeled]
                            share_weight_sum = float(np.sum(share_weights))
                            if share_weight_sum > 0.0:
                                share_weights = share_weights / share_weight_sum
                                share_probs = np.clip(forward["share_probs"][labeled], 1e-8, 1.0 - 1e-8)
                                share_targets = batch_share_targets[labeled].astype(np.float64)
                                dloss_dshare_logits = share_weights * (share_probs - share_targets)
                                grads["W_share"] += forward["share_hidden"][labeled].T @ dloss_dshare_logits
                                grads["b_share"] += np.array([np.sum(dloss_dshare_logits)], dtype=np.float64)
                                if self.actor_mode in SHARE_CONTEXT_MODES:
                                    grads["W_share_ctx"] += forward["share_context"][labeled].T @ dloss_dshare_logits
                                dh_share = dloss_dshare_logits[:, None] * self.params["W_share"][None, :]
                                dz_share = dh_share * (1.0 - forward["share_hidden"][labeled] ** 2)
                                if self.actor_mode in SHARE_DUAL_MODES:
                                    grads["W1_share"] += forward["obs"][labeled].T @ dz_share
                                    grads["b1_share"] += np.sum(dz_share, axis=0)
                                else:
                                    grads["W1"] += forward["obs"][labeled].T @ dz_share
                                    grads["b1"] += np.sum(dz_share, axis=0)
                                loss -= float(
                                    np.sum(
                                        share_weights
                                        * (
                                            share_targets * np.log(share_probs)
                                            + (1.0 - share_targets) * np.log(1.0 - share_probs)
                                        )
                                    )
                                )
                    predictions = self._deterministic_actions_from_forward(forward, action_mask=batch_masks)
                else:
                    grad_probs = np.zeros_like(probs)
                    selected_probs = np.clip(probs[np.arange(batch_size), batch_actions], 1e-8, 1.0)
                    grad_probs[np.arange(batch_size), batch_actions] = -normalized_weights / selected_probs
                    grads = self._actor_backward(forward=forward, grad_probs=grad_probs)
                    loss = -float(np.sum(normalized_weights * np.log(selected_probs)))
                    predictions = self._deterministic_actions_from_forward(forward, action_mask=batch_masks)
                grads = self._filter_grads(grads, allowed_names)
                grad_norm = self._clip_gradients(grads, max_grad_norm=max_grad_norm)
                for name, grad in grads.items():
                    self.params[name] -= learning_rate * grad
                accuracy = float(np.sum(normalized_weights * (predictions == batch_actions)))
                stats.append({"bc_loss": loss, "bc_accuracy": accuracy, "grad_norm": grad_norm})

        keys = stats[0].keys()
        return {key: float(np.mean([item[key] for item in stats])) for key in keys}

    def share_credit_update(
        self,
        obs: np.ndarray,
        targets: np.ndarray,
        weights: np.ndarray,
        learning_rate: float,
        epochs: int,
        minibatch_size: int,
        max_grad_norm: float,
        trainable_param_group: Optional[str] = None,
    ) -> Dict[str, float]:
        if self.actor_mode not in SHARE_TRIGGER_MODES:
            return {
                "share_credit_direct_loss": 0.0,
                "share_credit_direct_samples": 0.0,
                "share_credit_direct_positive_rate": 0.0,
                "share_credit_direct_grad_norm": 0.0,
            }
        obs = np.asarray(obs, dtype=np.float64)
        targets = np.asarray(targets, dtype=np.int64)
        weights = np.asarray(weights, dtype=np.float64)
        labeled_indices = np.where((targets >= 0) & (weights > 0.0))[0]
        if obs.shape[0] == 0 or labeled_indices.size == 0 or epochs <= 0:
            return {
                "share_credit_direct_loss": 0.0,
                "share_credit_direct_samples": 0.0,
                "share_credit_direct_positive_rate": 0.0,
                "share_credit_direct_grad_norm": 0.0,
            }

        stats: List[Dict[str, float]] = []
        allowed_names = self._resolve_trainable_param_names(trainable_param_group)
        for _ in range(epochs):
            order = self.rng.permutation(labeled_indices)
            for start in range(0, labeled_indices.size, minibatch_size):
                indices = order[start : start + minibatch_size]
                forward = self.forward(obs[indices])
                share_targets = targets[indices].astype(np.float64)
                share_weights = weights[indices].astype(np.float64)
                weight_sum = float(np.sum(share_weights))
                if weight_sum <= 0.0:
                    share_weights = np.full(indices.size, 1.0 / max(1, indices.size), dtype=np.float64)
                else:
                    share_weights = share_weights / weight_sum
                share_probs = np.clip(forward["share_probs"], 1e-8, 1.0 - 1e-8)
                dloss_dshare_logits = share_weights * (share_probs - share_targets)
                grads = {
                    "W_share": forward["share_hidden"].T @ dloss_dshare_logits,
                    "b_share": np.array([np.sum(dloss_dshare_logits)], dtype=np.float64),
                }
                if self.actor_mode in SHARE_CONTEXT_MODES:
                    grads["W_share_ctx"] = forward["share_context"].T @ dloss_dshare_logits
                dh_share = dloss_dshare_logits[:, None] * self.params["W_share"][None, :]
                dz_share = dh_share * (1.0 - forward["share_hidden"] ** 2)
                if self.actor_mode in SHARE_DUAL_MODES:
                    grads["W1_share"] = forward["obs"].T @ dz_share
                    grads["b1_share"] = np.sum(dz_share, axis=0)
                else:
                    grads["W1"] = forward["obs"].T @ dz_share
                    grads["b1"] = np.sum(dz_share, axis=0)
                loss = -float(
                    np.sum(
                        share_weights
                        * (
                            share_targets * np.log(share_probs)
                            + (1.0 - share_targets) * np.log(1.0 - share_probs)
                        )
                    )
                )
                grads = self._filter_grads(grads, allowed_names)
                grad_norm = self._clip_gradients(grads, max_grad_norm=max_grad_norm)
                for name, grad in grads.items():
                    self.params[name] -= learning_rate * grad
                stats.append(
                    {
                        "share_credit_direct_loss": loss,
                        "share_credit_direct_samples": float(indices.size),
                        "share_credit_direct_positive_rate": float(np.mean(share_targets)),
                        "share_credit_direct_grad_norm": grad_norm,
                    }
                )

        keys = stats[0].keys()
        return {key: float(np.mean([item[key] for item in stats])) for key in keys}

    def _update_minibatch(
        self,
        minibatch: Dict[str, np.ndarray],
        learning_rate: float,
        clip_ratio: float,
        value_coef: float,
        entropy_coef: float,
        max_grad_norm: float,
        share_credit_aux_coef: float = 0.0,
        trainable_param_group: Optional[str] = None,
    ) -> Dict[str, float]:
        obs = minibatch["obs"]
        actions = minibatch["actions"].astype(int)
        old_log_probs = minibatch["old_log_probs"]
        advantages = minibatch["advantages"]
        returns = minibatch["returns"]

        critic_obs = minibatch.get("critic_obs")
        action_masks = minibatch.get("action_masks")
        forward = self.forward(obs, critic_obs=critic_obs)
        probs = self._apply_action_mask(forward["probs"], action_mask=action_masks)
        values = forward["values"]
        hidden = forward["hidden"]
        critic_hidden = forward["critic_hidden"]
        entropy = -np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0)), axis=1)

        batch_size = obs.shape[0]
        action_selector = probs[np.arange(batch_size), actions]
        log_probs = np.log(np.clip(action_selector, 1e-8, 1.0))
        ratios = np.exp(log_probs - old_log_probs)
        clipped_ratios = np.clip(ratios, 1.0 - clip_ratio, 1.0 + clip_ratio)
        surrogate_1 = ratios * advantages
        surrogate_2 = clipped_ratios * advantages
        objective = np.minimum(surrogate_1, surrogate_2)
        policy_loss = -float(np.mean(objective))
        value_loss = float(np.mean((returns - values) ** 2))
        entropy_mean = float(np.mean(entropy))

        active_unclipped = ((advantages >= 0.0) & (ratios <= 1.0 + clip_ratio)) | (
            (advantages < 0.0) & (ratios >= 1.0 - clip_ratio)
        )
        dloss_dlog_prob = np.zeros(batch_size, dtype=np.float64)
        dloss_dlog_prob[active_unclipped] = -(ratios[active_unclipped] * advantages[active_unclipped]) / batch_size

        one_hot = np.zeros_like(probs)
        one_hot[np.arange(batch_size), actions] = 1.0
        dloss_dvalue = (2.0 * value_coef * (values - returns)) / batch_size

        grad_probs = np.zeros_like(probs)
        grad_probs[np.arange(batch_size), actions] = dloss_dlog_prob / np.clip(action_selector, 1e-8, 1.0)
        if entropy_coef != 0.0:
            grad_probs += (entropy_coef / batch_size) * (np.log(np.clip(probs, 1e-8, 1.0)) + 1.0)

        grads = self._actor_backward(forward=forward, grad_probs=grad_probs)
        share_credit_loss = 0.0
        share_credit_samples = 0.0
        share_credit_positive_rate = 0.0
        if share_credit_aux_coef > 0.0 and self.actor_mode in SHARE_TRIGGER_MODES:
            share_credit_targets = minibatch.get("share_credit_targets")
            share_credit_weights = minibatch.get("share_credit_weights")
            if share_credit_targets is not None and share_credit_weights is not None:
                share_credit_targets = np.asarray(share_credit_targets, dtype=np.int64)
                share_credit_weights = np.asarray(share_credit_weights, dtype=np.float64)
                labeled = (share_credit_targets >= 0) & (share_credit_weights > 0.0)
                if np.any(labeled):
                    normalized_weights = share_credit_weights[labeled]
                    weight_sum = float(np.sum(normalized_weights))
                    if weight_sum <= 0.0:
                        normalized_weights = np.full(
                            int(np.sum(labeled)),
                            1.0 / max(1, int(np.sum(labeled))),
                            dtype=np.float64,
                        )
                    else:
                        normalized_weights = normalized_weights / weight_sum
                    share_targets = share_credit_targets[labeled].astype(np.float64)
                    share_probs = np.clip(forward["share_probs"][labeled], 1e-8, 1.0 - 1e-8)
                    dloss_dshare_logits = share_credit_aux_coef * normalized_weights * (share_probs - share_targets)
                    grads["W_share"] += forward["share_hidden"][labeled].T @ dloss_dshare_logits
                    grads["b_share"] += np.array([np.sum(dloss_dshare_logits)], dtype=np.float64)
                    if self.actor_mode in SHARE_CONTEXT_MODES:
                        grads["W_share_ctx"] += forward["share_context"][labeled].T @ dloss_dshare_logits
                    dh_share = dloss_dshare_logits[:, None] * self.params["W_share"][None, :]
                    dz_share = dh_share * (1.0 - forward["share_hidden"][labeled] ** 2)
                    if self.actor_mode in SHARE_DUAL_MODES:
                        grads["W1_share"] += forward["obs"][labeled].T @ dz_share
                        grads["b1_share"] += np.sum(dz_share, axis=0)
                    else:
                        grads["W1"] += forward["obs"][labeled].T @ dz_share
                        grads["b1"] += np.sum(dz_share, axis=0)
                    share_credit_loss = -float(
                        np.sum(
                            normalized_weights
                            * (
                                share_targets * np.log(share_probs)
                                + (1.0 - share_targets) * np.log(1.0 - share_probs)
                            )
                        )
                    )
                    share_credit_samples = float(np.sum(labeled))
                    share_credit_positive_rate = float(np.mean(share_targets))
        if self.use_centralized_critic:
            grads["W_v_critic"] = critic_hidden.T @ dloss_dvalue
            grads["b_v_critic"] = np.array([np.sum(dloss_dvalue)], dtype=np.float64)
            dh_critic = dloss_dvalue[:, None] * self.params["W_v_critic"][None, :]
            dz_critic = dh_critic * (1.0 - critic_hidden ** 2)
            grads["W1_critic"] = critic_obs.T @ dz_critic
            grads["b1_critic"] = np.sum(dz_critic, axis=0)
        else:
            grads["W_v"] = hidden.T @ dloss_dvalue
            grads["b_v"] = np.array([np.sum(dloss_dvalue)], dtype=np.float64)
            dh_value = dloss_dvalue[:, None] * self.params["W_v"][None, :]
            dz_value = dh_value * (1.0 - hidden ** 2)
            grads["W1"] += forward["obs"].T @ dz_value
            grads["b1"] += np.sum(dz_value, axis=0)

        allowed_names = self._resolve_trainable_param_names(trainable_param_group)
        grads = self._filter_grads(grads, allowed_names)
        grad_norm = self._clip_gradients(grads, max_grad_norm=max_grad_norm)
        for name, grad in grads.items():
            self.params[name] -= learning_rate * grad

        return {
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy_mean,
            "grad_norm": grad_norm,
            "share_credit_loss": share_credit_loss,
            "share_credit_samples": share_credit_samples,
            "share_credit_positive_rate": share_credit_positive_rate,
        }

    def _clip_gradients(self, grads: Dict[str, np.ndarray], max_grad_norm: float) -> float:
        total_norm = 0.0
        for grad in grads.values():
            total_norm += float(np.sum(grad ** 2))
        total_norm = float(np.sqrt(total_norm))
        if total_norm <= max_grad_norm or total_norm == 0.0:
            return total_norm
        scale = max_grad_norm / total_norm
        for name in grads:
            grads[name] *= scale
        return total_norm


class ScriptedPolicySet:
    @staticmethod
    def action_names() -> Dict[int, str]:
        return ACTION_NAMES

    @staticmethod
    def random(env: ViabilityWorldMinimal, rng: np.random.RandomState) -> np.ndarray:
        actions = np.full(env.num_agents, 6, dtype=int)
        for agent in env.agents:
            if agent.alive:
                actions[agent.agent_id] = int(rng.randint(0, env.action_space_n))
        return actions

    @staticmethod
    def greedy_forage(env: ViabilityWorldMinimal, rng: np.random.RandomState) -> np.ndarray:
        actions = np.full(env.num_agents, 6, dtype=int)
        for agent in env.agents:
            if not agent.alive:
                continue
            x, y = agent.position
            if env.food_active[x, y]:
                actions[agent.agent_id] = 4
                continue
            move = ScriptedPolicySet._move_toward_nearest_food(env, agent.position)
            actions[agent.agent_id] = move if move is not None else int(rng.choice([0, 1, 2, 3, 6]))
        return actions

    @staticmethod
    def homeostatic_forage(env: ViabilityWorldMinimal, rng: np.random.RandomState) -> np.ndarray:
        actions = np.full(env.num_agents, 6, dtype=int)
        for agent in env.agents:
            if not agent.alive:
                continue
            if agent.energy > env.setpoint:
                actions[agent.agent_id] = 6
                continue
            x, y = agent.position
            if env.food_active[x, y]:
                actions[agent.agent_id] = 4
                continue
            move = ScriptedPolicySet._move_toward_nearest_food(env, agent.position)
            actions[agent.agent_id] = move if move is not None else int(rng.choice([0, 1, 2, 3, 6]))
        return actions

    @staticmethod
    def share_if_adjacent_and_partner_low_proxy(
        env: ViabilityWorldMinimal,
        rng: np.random.RandomState,
    ) -> np.ndarray:
        actions = np.full(env.num_agents, 6, dtype=int)
        distress_cutoff = env.death_threshold + 0.25 * max(1e-8, env.setpoint - env.death_threshold)
        for agent in env.agents:
            if not agent.alive:
                continue
            adjacent = ScriptedPolicySet._adjacent_live_agents(env, agent.agent_id)
            needy = [other for other in adjacent if other.energy <= distress_cutoff]
            if needy and agent.energy > env.setpoint:
                actions[agent.agent_id] = 5
                continue
            x, y = agent.position
            if env.food_active[x, y]:
                actions[agent.agent_id] = 4
                continue
            move = ScriptedPolicySet._move_toward_lowest_energy_neighbor_or_food(env, agent.agent_id)
            actions[agent.agent_id] = move if move is not None else int(rng.choice([0, 1, 2, 3, 6]))
        return actions

    @staticmethod
    def oracle_helper(env: ViabilityWorldMinimal, rng: np.random.RandomState) -> np.ndarray:
        actions = np.full(env.num_agents, 6, dtype=int)
        distress_cutoff = 0.30
        energy_cutoff = 0.85
        for agent in env.agents:
            if not agent.alive:
                continue
            if agent.energy > energy_cutoff:
                adjacent_distressed = [
                    other
                    for other in ScriptedPolicySet._adjacent_live_agents(env, agent.agent_id)
                    if other.energy < distress_cutoff
                ]
                if adjacent_distressed:
                    actions[agent.agent_id] = 5
                    continue
                visible_distressed = ScriptedPolicySet._visible_live_agents_below_energy(
                    env=env,
                    agent_id=agent.agent_id,
                    energy_threshold=distress_cutoff,
                )
                if visible_distressed:
                    target = min(visible_distressed, key=lambda other: (other.energy, other.agent_id))
                    actions[agent.agent_id] = ScriptedPolicySet._direction_toward(agent.position, target.position)
                    continue
            x, y = agent.position
            if env.food_active[x, y]:
                actions[agent.agent_id] = 4
                continue
            move = ScriptedPolicySet._move_toward_nearest_food(env, agent.position)
            actions[agent.agent_id] = move if move is not None else int(rng.choice([0, 1, 2, 3, 6]))
        return actions

    @staticmethod
    def blind_neighbor_helper(env: ViabilityWorldMinimal, rng: np.random.RandomState) -> np.ndarray:
        actions = np.full(env.num_agents, 6, dtype=int)
        energy_cutoff = 0.95
        for agent in env.agents:
            if not agent.alive:
                continue
            if agent.energy > energy_cutoff and ScriptedPolicySet._adjacent_live_agents(env, agent.agent_id):
                actions[agent.agent_id] = 5
                continue
            x, y = agent.position
            if env.food_active[x, y]:
                actions[agent.agent_id] = 4
                continue
            move = ScriptedPolicySet._move_toward_nearest_food(env, agent.position)
            actions[agent.agent_id] = move if move is not None else int(rng.choice([0, 1, 2, 3, 6]))
        return actions

    @staticmethod
    def _adjacent_live_agents(env: ViabilityWorldMinimal, agent_id: int) -> List:
        origin = env.agents[agent_id].position
        output = []
        for other in env.agents:
            if other.agent_id == agent_id or not other.alive:
                continue
            distance = abs(origin[0] - other.position[0]) + abs(origin[1] - other.position[1])
            if distance == 1:
                output.append(other)
        return output

    @staticmethod
    def _visible_live_agents_below_energy(
        env: ViabilityWorldMinimal,
        agent_id: int,
        energy_threshold: float,
    ) -> List:
        origin = env.agents[agent_id].position
        output = []
        for other in env.agents:
            if other.agent_id == agent_id or not other.alive:
                continue
            distance = abs(origin[0] - other.position[0]) + abs(origin[1] - other.position[1])
            if distance <= env.obs_radius and other.energy < energy_threshold:
                output.append(other)
        return output

    @staticmethod
    def _move_toward_nearest_food(
        env: ViabilityWorldMinimal,
        position: Tuple[int, int],
    ) -> Optional[int]:
        x, y = position
        visible_positions = []
        for xx in range(max(0, x - env.obs_radius), min(env.grid_size, x + env.obs_radius + 1)):
            for yy in range(max(0, y - env.obs_radius), min(env.grid_size, y + env.obs_radius + 1)):
                if env.food_active[xx, yy]:
                    distance = abs(xx - x) + abs(yy - y)
                    if distance > 0:
                        visible_positions.append((distance, xx, yy))
        if visible_positions:
            visible_positions.sort()
            _, tx, ty = visible_positions[0]
            return ScriptedPolicySet._direction_toward(position, (tx, ty))
        return ScriptedPolicySet._move_toward_highest_visible_food_count(env, position)

    @staticmethod
    def _move_toward_highest_visible_food_count(
        env: ViabilityWorldMinimal,
        position: Tuple[int, int],
    ) -> Optional[int]:
        best_action = None
        best_score = -1
        x, y = position
        for action in [0, 1, 2, 3, 6]:
            if action in [0, 1, 2, 3]:
                dx, dy = {
                    0: (-1, 0),
                    1: (0, 1),
                    2: (1, 0),
                    3: (0, -1),
                }[action]
                nx = int(np.clip(x + dx, 0, env.grid_size - 1))
                ny = int(np.clip(y + dy, 0, env.grid_size - 1))
            else:
                nx, ny = x, y
            score = 0
            for xx in range(max(0, nx - env.obs_radius), min(env.grid_size, nx + env.obs_radius + 1)):
                for yy in range(max(0, ny - env.obs_radius), min(env.grid_size, ny + env.obs_radius + 1)):
                    score += int(env.food_active[xx, yy])
            if score > best_score:
                best_score = score
                best_action = action
        return best_action

    @staticmethod
    def _move_toward_lowest_energy_neighbor_or_food(
        env: ViabilityWorldMinimal,
        agent_id: int,
    ) -> Optional[int]:
        agent = env.agents[agent_id]
        live_others = [other for other in env.agents if other.agent_id != agent_id and other.alive]
        if live_others:
            live_others.sort(key=lambda other: (other.energy, other.agent_id))
            return ScriptedPolicySet._direction_toward(agent.position, live_others[0].position)
        return ScriptedPolicySet._move_toward_nearest_food(env, agent.position)

    @staticmethod
    def _direction_toward(source: Tuple[int, int], target: Tuple[int, int]) -> int:
        dx = target[0] - source[0]
        dy = target[1] - source[1]
        if abs(dx) >= abs(dy) and dx != 0:
            return 2 if dx > 0 else 0
        if dy != 0:
            return 1 if dy > 0 else 3
        return 6

    @staticmethod
    def by_name(name: str):
        lookup = {
            "random": ScriptedPolicySet.random,
            "greedy_forage": ScriptedPolicySet.greedy_forage,
            "homeostatic_forage": ScriptedPolicySet.homeostatic_forage,
            "share_if_adjacent_and_partner_low_proxy": ScriptedPolicySet.share_if_adjacent_and_partner_low_proxy,
            "oracle_helper": ScriptedPolicySet.oracle_helper,
            "blind_neighbor_helper": ScriptedPolicySet.blind_neighbor_helper,
        }
        if name not in lookup:
            raise KeyError(f"Unknown scripted policy: {name}")
        return lookup[name]
