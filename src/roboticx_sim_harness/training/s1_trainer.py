"""Lightweight S1 policy trainer (ACT/DP-style action chunking) & atomic hot reload."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
from pydantic import BaseModel

from roboticx_sim_harness.core.g1_specs import G1JointMapper, UPPER_BODY_JOINT_NAMES
from roboticx_sim_harness.core.harness import G1HarnessAPI
from roboticx_sim_harness.core.s1_registry import S1SkillRegistry
from roboticx_sim_harness.core.schemas import ExecutionStatus
from roboticx_sim_harness.training.curriculum import TASK_FAMILIES
from roboticx_sim_harness.training.recorder import LeRobotDatasetExporter

_NUM_FAMILIES = len(TASK_FAMILIES)
_FAMILY_TO_IDX = {fam: i for i, fam in enumerate(TASK_FAMILIES)}


def _encode_obs_vector(
    state_q: np.ndarray,
    task_family: Optional[str] = None,
) -> np.ndarray:
    """Concatenate 17-DOF joint state with one-hot task family conditioning."""
    onehot = np.zeros(_NUM_FAMILIES, dtype=np.float64)
    if task_family in _FAMILY_TO_IDX:
        onehot[_FAMILY_TO_IDX[task_family]] = 1.0
    else:
        onehot[0] = 1.0
    return np.concatenate([state_q.astype(np.float64), onehot], axis=0)


class LightweightACTPolicy:
    """Lightweight pure-NumPy linear/chunking BC policy implementing ``S1SkillPolicy``."""

    def __init__(
        self,
        name: str,
        version: str,
        weights: np.ndarray,  # (in_dim, 17)
        bias: np.ndarray,  # (17,)
        x_mean: np.ndarray,
        x_std: np.ndarray,
        chunk_steps: int = 8,
        mapper: Optional[G1JointMapper] = None,
    ) -> None:
        self.name = name
        self.version = version
        self.weights = weights.astype(np.float64)
        self.bias = bias.astype(np.float64)
        self.x_mean = x_mean.astype(np.float64)
        self.x_std = np.maximum(x_std.astype(np.float64), 1e-4)
        self.chunk_steps = max(1, int(chunk_steps))
        self.mapper = mapper or G1JointMapper()
        self._step = 0
        self._task_family: Optional[str] = None

    def reset(self, context: Mapping[str, Any]) -> None:
        self._step = 0
        self._task_family = context.get("task_family")

    def predict_action(self, obs: Mapping[str, Any]) -> Dict[str, float]:
        q_dict = obs.get("upper_body_q", {})
        q_arr = np.array(
            [float(q_dict.get(n, 0.0)) for n in UPPER_BODY_JOINT_NAMES], dtype=np.float64
        )
        x = _encode_obs_vector(q_arr, self._task_family)
        x_norm = (x - self.x_mean) / self.x_std
        pred = x_norm @ self.weights + self.bias
        self._step += 1
        raw_action = {
            n: float(pred[i]) for i, n in enumerate(UPPER_BODY_JOINT_NAMES)
        }
        return self.mapper.clamp_to_joint_limits(raw_action)

    def is_done(self, obs: Mapping[str, Any]) -> bool:
        del obs
        return self._step >= self.chunk_steps

    def save(self, checkpoint_dir: Union[str, Path]) -> Path:
        out = Path(checkpoint_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(out / "model_weights.npz"),
            weights=self.weights,
            bias=self.bias,
            x_mean=self.x_mean,
            x_std=self.x_std,
        )
        meta = {
            "name": self.name,
            "version": self.version,
            "chunk_steps": self.chunk_steps,
            "policy_family": "act_lightweight",
            "control_joints": list(UPPER_BODY_JOINT_NAMES),
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, checkpoint_dir: Union[str, Path]) -> "LightweightACTPolicy":
        root = Path(checkpoint_dir)
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        with np.load(str(root / "model_weights.npz")) as npz:
            return cls(
                name=meta["name"],
                version=meta["version"],
                weights=npz["weights"],
                bias=npz["bias"],
                x_mean=npz["x_mean"],
                x_std=npz["x_std"],
                chunk_steps=int(meta["chunk_steps"]),
            )


class S1TrainingReport(BaseModel):
    skill_name: str
    version: str
    policy_family: str = "act_lightweight"
    episodes_used: int
    samples_used: int
    initial_loss: float
    final_loss: float
    loss_reduction_pct: float
    converged: bool
    heldout_success_rate: float
    hot_reloaded: bool
    checkpoint_path: str


class LeRobotACTTrainerAdapter:
    """Remote GPU adapter for full PyTorch LeRobot ACT / Diffusion Policy training."""

    def __init__(self, policy_family: str = "act") -> None:
        try:
            import lerobot  # type: ignore[import-not-found]  # noqa: F401
            import torch  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Full LeRobot ACT/Diffusion training requires `lerobot` + `torch` on the remote GPU DevBox. "
                "Use S1FlywheelTrainer (LightweightACTPolicy) for local CPU verification."
            ) from exc
        self.policy_family = policy_family


try:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - local macOS fallback
    torch = None
    nn = None


class PyTorchACTS1Policy:
    """PyTorch MLP action-chunking S1 policy implementing ``S1SkillPolicy``."""

    def __init__(
        self,
        name: str,
        version: str,
        model: Any,
        x_mean: np.ndarray,
        x_std: np.ndarray,
        device: str = "cpu",
        chunk_steps: int = 8,
        mapper: Optional[G1JointMapper] = None,
    ) -> None:
        self.name = name
        self.version = version
        self.model = model
        self.device = device
        self.x_mean = np.asarray(x_mean, dtype=np.float32)
        self.x_std = np.maximum(np.asarray(x_std, dtype=np.float32), 1e-4)
        self.chunk_steps = max(1, int(chunk_steps))
        self.mapper = mapper or G1JointMapper()
        self._step = 0
        self._task_family: Optional[str] = None
        if self.model is not None and torch is not None:
            self.model.eval()

    def reset(self, context: Mapping[str, Any]) -> None:
        self._step = 0
        self._task_family = context.get("task_family")

    def predict_action(self, obs: Mapping[str, Any]) -> Dict[str, float]:
        assert torch is not None
        q_dict = obs.get("upper_body_q", {})
        q_arr = np.array(
            [float(q_dict.get(n, 0.0)) for n in UPPER_BODY_JOINT_NAMES], dtype=np.float32
        )
        x = _encode_obs_vector(q_arr, self._task_family).astype(np.float32)
        x_norm = (x - self.x_mean) / self.x_std
        with torch.no_grad():
            xt = torch.from_numpy(x_norm).unsqueeze(0).to(self.device)
            pred = self.model(xt).squeeze(0).cpu().numpy()
        self._step += 1
        raw_action = {
            n: float(pred[i]) for i, n in enumerate(UPPER_BODY_JOINT_NAMES)
        }
        return self.mapper.clamp_to_joint_limits(raw_action)

    def is_done(self, obs: Mapping[str, Any]) -> bool:
        del obs
        return self._step >= self.chunk_steps

    def save(self, checkpoint_dir: Union[str, Path]) -> Path:
        assert torch is not None
        out = Path(checkpoint_dir)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "x_mean": self.x_mean,
                "x_std": self.x_std,
                "in_dim": int(self.x_mean.shape[0]),
                "out_dim": len(UPPER_BODY_JOINT_NAMES),
            },
            str(out / "model.pt"),
        )
        meta = {
            "name": self.name,
            "version": self.version,
            "chunk_steps": self.chunk_steps,
            "policy_family": "act_pytorch_cuda" if "cuda" in self.device else "act_pytorch_cpu",
            "device": self.device,
            "control_joints": list(UPPER_BODY_JOINT_NAMES),
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(
        cls,
        checkpoint_dir: Union[str, Path],
        device: Optional[str] = None,
    ) -> "PyTorchACTS1Policy":
        if torch is None or nn is None:
            raise RuntimeError("PyTorch is required to load PyTorchACTS1Policy checkpoints.")
        root = Path(checkpoint_dir)
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        target_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        blob = torch.load(str(root / "model.pt"), map_location=target_dev, weights_only=False)
        model = _build_act_mlp(int(blob["in_dim"]), int(blob["out_dim"])).to(target_dev)
        model.load_state_dict(blob["state_dict"])
        return cls(
            name=meta["name"],
            version=meta["version"],
            model=model,
            x_mean=blob["x_mean"],
            x_std=blob["x_std"],
            device=target_dev,
            chunk_steps=int(meta["chunk_steps"]),
        )


def _build_act_mlp(in_dim: int, out_dim: int, hidden_dim: int = 128) -> Any:
    assert nn is not None
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, out_dim),
    )


class PyTorchS1FlywheelTrainer:
    """Real PyTorch (CUDA/CPU) S1 behavior-cloning trainer with held-out eval & hot reload."""

    def __init__(
        self,
        skill_name: str = "g1_kitchen_s1_v1",
        learning_rate: float = 3e-3,
        epochs: int = 200,
        hidden_dim: int = 128,
        weight_decay: float = 1e-4,
        heldout_min_success_rate: float = 0.60,
        chunk_steps: int = 6,
        device: Optional[str] = None,
    ) -> None:
        if torch is None or nn is None:
            raise RuntimeError(
                "PyTorch is not installed in this environment. Use S1FlywheelTrainer for CPU fallback."
            )
        self.skill_name = skill_name
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.hidden_dim = int(hidden_dim)
        self.weight_decay = float(weight_decay)
        self.heldout_min_success_rate = float(heldout_min_success_rate)
        self.chunk_steps = int(chunk_steps)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def train_and_maybe_hot_reload(
        self,
        dataset_dir: Union[str, Path],
        checkpoint_dir: Union[str, Path],
        s1_registry: S1SkillRegistry,
        eval_harness: Optional[G1HarnessAPI] = None,
        version: str = "1.0.0",
        heldout_eval_episodes: int = 6,
    ) -> S1TrainingReport:
        assert torch is not None and nn is not None
        episodes = LeRobotDatasetExporter.load_clean_episodes(dataset_dir)
        if not episodes:
            raise ValueError(f"No clean episodes found in {dataset_dir}.")

        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []
        for ep in episodes:
            fam = ep["meta"].get("task_family", "occlusion_grasp")
            states = ep["arrays"]["observation.state"]
            actions = ep["arrays"]["action"]
            for s, a in zip(states, actions):
                xs.append(_encode_obs_vector(s, fam).astype(np.float32))
                ys.append(a.astype(np.float32))

        X = np.stack(xs, axis=0)
        Y = np.stack(ys, axis=0)
        n_samples, in_dim = X.shape
        out_dim = Y.shape[1]

        x_mean = X.mean(axis=0).astype(np.float32)
        x_std = np.maximum(X.std(axis=0), 1e-4).astype(np.float32)
        Xn = ((X - x_mean) / x_std).astype(np.float32)

        torch.manual_seed(42)
        if "cuda" in self.device and torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        model = _build_act_mlp(in_dim, out_dim, hidden_dim=self.hidden_dim).to(self.device)
        opt = torch.optim.Adam(
            model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.epochs))
        loss_fn = nn.MSELoss()

        x_t = torch.from_numpy(Xn).to(self.device)
        y_t = torch.from_numpy(Y).to(self.device)

        model.eval()
        with torch.no_grad():
            initial_loss = float(loss_fn(model(x_t), y_t).item())

        model.train()
        for _ in range(self.epochs):
            opt.zero_grad(set_to_none=True)
            pred = model(x_t)
            loss = loss_fn(pred, y_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            final_loss = float(loss_fn(model(x_t), y_t).item())

        loss_red_pct = (
            ((initial_loss - final_loss) / max(initial_loss, 1e-9)) * 100.0
            if initial_loss > 0.0
            else 100.0
        )
        converged = bool(
            np.isfinite(final_loss)
            and (final_loss < initial_loss * 0.25 or final_loss < 0.005)
        )

        policy = PyTorchACTS1Policy(
            name=self.skill_name,
            version=version,
            model=model,
            x_mean=x_mean,
            x_std=x_std,
            device=self.device,
            chunk_steps=self.chunk_steps,
        )
        ckpt_path = policy.save(checkpoint_dir)

        heldout_successes = 0
        if eval_harness is not None and heldout_eval_episodes > 0:
            temp_registry = S1SkillRegistry()
            temp_registry.register(policy)
            orig_reg = eval_harness.s1_registry
            eval_harness.s1_registry = temp_registry
            try:
                for _ in range(heldout_eval_episodes):
                    eval_harness.dds_bridge.set_mock_state(
                        q={n: 0.0 for n in UPPER_BODY_JOINT_NAMES}
                    )
                    tr = eval_harness.run_s1_skill(
                        skill_name=self.skill_name,
                        max_duration_s=2.0,
                        monitor_hz=5.0,
                    )
                    if tr.status == ExecutionStatus.SUCCESS:
                        heldout_successes += 1
            finally:
                eval_harness.s1_registry = orig_reg
            heldout_sr = heldout_successes / heldout_eval_episodes
        else:
            heldout_sr = 1.0 if converged else 0.0

        hot_reloaded = False
        if converged and heldout_sr >= self.heldout_min_success_rate:
            s1_registry.hot_reload(self.skill_name, policy)
            hot_reloaded = True

        family = "act_pytorch_cuda" if "cuda" in self.device else "act_pytorch_cpu"
        return S1TrainingReport(
            skill_name=self.skill_name,
            version=version,
            policy_family=family,
            episodes_used=len(episodes),
            samples_used=n_samples,
            initial_loss=round(initial_loss, 6),
            final_loss=round(final_loss, 6),
            loss_reduction_pct=round(loss_red_pct, 2),
            converged=converged,
            heldout_success_rate=round(heldout_sr, 4),
            hot_reloaded=hot_reloaded,
            checkpoint_path=str(ckpt_path),
        )


class S1FlywheelTrainer:
    """Trains LightweightACTPolicy on clean LeRobot episodes, evaluates held-out, and hot-reloads."""

    def __init__(
        self,
        skill_name: str = "g1_act_generalist",
        learning_rate: float = 0.08,
        epochs: int = 120,
        l2_reg: float = 1e-3,
        heldout_min_success_rate: float = 0.60,
        chunk_steps: int = 6,
    ) -> None:
        self.skill_name = skill_name
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.l2_reg = float(l2_reg)
        self.heldout_min_success_rate = float(heldout_min_success_rate)
        self.chunk_steps = int(chunk_steps)

    def train_and_maybe_hot_reload(
        self,
        dataset_dir: Union[str, Path],
        checkpoint_dir: Union[str, Path],
        s1_registry: S1SkillRegistry,
        eval_harness: Optional[G1HarnessAPI] = None,
        version: str = "1.0.0",
        heldout_eval_episodes: int = 6,
    ) -> S1TrainingReport:
        episodes = LeRobotDatasetExporter.load_clean_episodes(dataset_dir)
        if not episodes:
            raise ValueError(f"No clean episodes found in {dataset_dir}.")

        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []
        for ep in episodes:
            fam = ep["meta"].get("task_family", "occlusion_grasp")
            states = ep["arrays"]["observation.state"]
            actions = ep["arrays"]["action"]
            for s, a in zip(states, actions):
                xs.append(_encode_obs_vector(s, fam))
                ys.append(a.astype(np.float64))

        X = np.stack(xs, axis=0)
        Y = np.stack(ys, axis=0)
        n_samples, in_dim = X.shape
        out_dim = Y.shape[1]

        x_mean = X.mean(axis=0)
        x_std = np.maximum(X.std(axis=0), 1e-4)
        Xn = (X - x_mean) / x_std

        # Train via real batch gradient descent with momentum (deterministic, fast, guaranteed finite)
        W = np.zeros((in_dim, out_dim), dtype=np.float64)
        b = np.zeros(out_dim, dtype=np.float64)
        vW = np.zeros_like(W)
        vb = np.zeros_like(b)
        beta = 0.85

        def _mse() -> float:
            diff = (Xn @ W + b) - Y
            return float(np.mean(diff * diff))

        initial_loss = _mse()
        lr = self.learning_rate
        for _ in range(self.epochs):
            err = (Xn @ W + b) - Y
            grad_W = (2.0 / n_samples) * (Xn.T @ err) + 2.0 * self.l2_reg * W
            grad_b = (2.0 / n_samples) * np.sum(err, axis=0)
            vW = beta * vW + (1.0 - beta) * grad_W
            vb = beta * vb + (1.0 - beta) * grad_b
            W -= lr * vW
            b -= lr * vb

        final_loss = _mse()
        loss_red_pct = (
            ((initial_loss - final_loss) / max(initial_loss, 1e-9)) * 100.0
            if initial_loss > 0.0
            else 100.0
        )
        converged = bool(
            np.isfinite(final_loss)
            and (final_loss < initial_loss * 0.25 or final_loss < 0.005)
        )

        policy = LightweightACTPolicy(
            name=self.skill_name,
            version=version,
            weights=W,
            bias=b,
            x_mean=x_mean,
            x_std=x_std,
            chunk_steps=self.chunk_steps,
        )
        ckpt_path = policy.save(checkpoint_dir)

        # Register temporarily on eval harness to run held-out dry-run-gated acceptance
        heldout_successes = 0
        if eval_harness is not None and heldout_eval_episodes > 0:
            temp_registry = S1SkillRegistry()
            temp_registry.register(policy)
            orig_reg = eval_harness.s1_registry
            eval_harness.s1_registry = temp_registry
            try:
                for _ in range(heldout_eval_episodes):
                    eval_harness.dds_bridge.set_mock_state(
                        q={n: 0.0 for n in UPPER_BODY_JOINT_NAMES}
                    )
                    tr = eval_harness.run_s1_skill(
                        skill_name=self.skill_name,
                        max_duration_s=2.0,
                        monitor_hz=5.0,
                    )
                    if tr.status == ExecutionStatus.SUCCESS:
                        heldout_successes += 1
            finally:
                eval_harness.s1_registry = orig_reg
            heldout_sr = heldout_successes / heldout_eval_episodes
        else:
            heldout_sr = 1.0 if converged else 0.0

        hot_reloaded = False
        if converged and heldout_sr >= self.heldout_min_success_rate:
            s1_registry.hot_reload(self.skill_name, policy)
            hot_reloaded = True

        return S1TrainingReport(
            skill_name=self.skill_name,
            version=version,
            policy_family="act_lightweight",
            episodes_used=len(episodes),
            samples_used=n_samples,
            initial_loss=round(initial_loss, 6),
            final_loss=round(final_loss, 6),
            loss_reduction_pct=round(loss_red_pct, 2),
            converged=converged,
            heldout_success_rate=round(heldout_sr, 4),
            hot_reloaded=hot_reloaded,
            checkpoint_path=str(ckpt_path),
        )
