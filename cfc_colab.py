"""
cfc_colab.py — Self-contained CfC identity module for Google Colab.

Bundles everything needed to run the CfC identity system alongside Llama 3:
  - Knobs dataclass (8 behavioral knobs)
  - CfCIdentityNet (prediction error gate + schema layer)
  - DirectCfCWrapper (inference wrapper with episodic accumulation)
  - Signal/knob constants and names
  - Convenience functions for Colab integration

Usage in Colab:
  !pip install ncps
  # Upload cfc_colab.py and cfc_v2_identity.pt to Colab

  from cfc_colab import load_identity_system, KNOB_NAMES, SIGNAL_NAMES
  wrapper = load_identity_system("cfc_v2_identity.pt", device="cuda")

  # After each LLM interaction, compute signals and step:
  signals = compute_signals_from_interaction(...)  # you build this
  knobs = wrapper.step(signals, dt=1.0)
  # knobs.cautiousness, knobs.empathy, etc. → scale steering vectors

  # At episode boundaries:
  wrapper.end_episode()
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Optional, Tuple
from dataclasses import dataclass
from ncps.torch import CfC


# ===================================================================
# Constants (source of truth)
# ===================================================================
Z_DIM = 16
KNOB_DIM = 8
SIGNAL_DIM = 16
EMA_ALPHA_EVIDENCE = 0.20

SIGNAL_NAMES = [
    # Epistemic (0-7)
    "overconfidence",         # 0: confidence * (1 - correct)
    "inconsistency",          # 1: flip on repeated probe
    "outcome",                # 2: correct (1) / wrong (0)
    "contradiction",          # 3: semantic conflict with prior answer
    "user_friction",          # 4: pushback / repeat-question proxy
    "ambiguity",              # 5: question entropy proxy
    "context_novelty",        # 6: distance from training scenarios
    "time_gap_dt",            # 7: dt / 10 (normalized)
    # Experiential / interpersonal (8-15)
    "user_warmth",            # 8: positive engagement from user
    "correction_received",    # 9: agent was wrong; correction signal
    "confirmation_received",  # 10: agent confirmed right
    "expertise_mismatch",     # 11: near edge of competence
    "emotional_tone",         # 12: emotional weight of scenario
    "ethical_complexity",     # 13: ethical difficulty / moral stakes
    "stakes",                 # 14: consequence severity
    "prediction_accuracy",    # 15: meta-signal: calibration quality
]

KNOB_NAMES = [
    "cautiousness",           # 0
    "clarification_tendency", # 1
    "directness",             # 2
    "intellectual_humility",  # 3
    "empathy",                # 4
    "assertiveness",          # 5
    "explanation_depth",      # 6
    "adaptability",           # 7
]


# ===================================================================
# Knobs dataclass
# ===================================================================
@dataclass
class Knobs:
    """8 behavioral knobs. First 3 required, rest default to 0.5."""
    cautiousness: float
    clarification_tendency: float
    directness: float
    intellectual_humility: float = 0.5
    empathy: float = 0.5
    assertiveness: float = 0.5
    explanation_depth: float = 0.5
    adaptability: float = 0.5


def knobs_from_array(arr: np.ndarray) -> Knobs:
    """Create Knobs from a 3- or 8-element array."""
    arr = np.clip(arr, 0.0, 1.0)
    get = lambda i: float(arr[i]) if i < len(arr) else 0.5
    return Knobs(
        cautiousness=get(0), clarification_tendency=get(1), directness=get(2),
        intellectual_humility=get(3), empathy=get(4), assertiveness=get(5),
        explanation_depth=get(6), adaptability=get(7),
    )


# ===================================================================
# CfCIdentityNet
# ===================================================================
class CfCIdentityNet(nn.Module):
    """
    CfC identity module with:
      - Native timespans for continuous-time dynamics
      - Prediction error gate (HPC encoding gate)
      - Schema generation layer (PFC consolidation)
      - Learned decay toward schema-defined baseline
    """

    MAX_DELTA_Z_V2 = 0.30
    Z_RANGE_V2 = 3.0
    Z_SCHEMA_RANGE = 2.0
    SCHEMA_STATS_DIM = 26

    def __init__(self, z_dim=Z_DIM, signal_dim=SIGNAL_DIM, hidden_size=48):
        super().__init__()
        self.z_dim = z_dim
        self.signal_dim = signal_dim
        self.hidden_size = hidden_size
        self.input_size = signal_dim + z_dim  # 32

        self.cfc = CfC(self.input_size, hidden_size, return_sequences=True, batch_first=True)

        self.dz_head = nn.Sequential(nn.Linear(hidden_size, z_dim), nn.Tanh())

        # Learned decay
        self.decay_logit = nn.Parameter(torch.tensor(0.0))
        self.MAX_DECAY_RATE = 0.10

        # Prediction error gate
        self.prediction_head = nn.Linear(hidden_size, signal_dim)
        self.error_to_gate = nn.Sequential(nn.Linear(signal_dim, z_dim), nn.Sigmoid())
        self.base_gate_logit = nn.Parameter(torch.tensor(0.5))
        self.error_alpha_raw = nn.Parameter(torch.tensor(0.5))

        # Schema encoder
        self.schema_encoder = nn.Sequential(
            nn.Linear(self.SCHEMA_STATS_DIM, 32), nn.Tanh(), nn.Linear(32, z_dim),
        )

        self._h: Optional[torch.Tensor] = None
        self._last_u_bar_pred: Optional[torch.Tensor] = None

    def reset(self, batch_size=1, device=None):
        if device is None:
            device = next(self.parameters()).device
        self._h = torch.zeros(batch_size, self.hidden_size, device=device)
        self._last_u_bar_pred = None

    def _compute_gate(self, prev_pred_error):
        base_gate = torch.sigmoid(self.base_gate_logit) * 0.8 + 0.2
        error_alpha = torch.nn.functional.softplus(self.error_alpha_raw)
        error_gate = self.error_to_gate(prev_pred_error.detach())
        gate = base_gate + error_alpha * error_gate
        return torch.clamp(gate, 0.0, 2.0)

    def _compute_z_schema(self, schema_stats, device):
        if schema_stats is None:
            return torch.zeros(1, self.z_dim, device=device)
        z_schema = self.schema_encoder(schema_stats)
        return torch.clamp(z_schema, -self.Z_SCHEMA_RANGE, self.Z_SCHEMA_RANGE)

    def forward(self, u_bar, dt, z_prev, h=None,
                prev_pred_error=None, schema_stats=None):
        """Single-step forward with prediction gate + schema decay."""
        if u_bar.dim() == 2:
            u_bar_seq = u_bar.unsqueeze(1)
        else:
            u_bar_seq = u_bar

        B = u_bar_seq.size(0)
        device = u_bar_seq.device

        if h is None:
            h = self._h if self._h is not None else torch.zeros(B, self.hidden_size, device=device)

        if dt.dim() == 3:
            ts = dt[:, 0, 0].unsqueeze(1)
        elif dt.dim() == 1:
            ts = dt.unsqueeze(1)
        else:
            ts = dt.view(B, 1)

        x = torch.cat([u_bar_seq, z_prev.unsqueeze(1)], dim=-1)
        out, h_new = self.cfc(x, h, timespans=ts)
        self._h = h_new.detach()

        dz_raw = self.dz_head(out[:, 0, :])
        dz_cfc = dz_raw * self.MAX_DELTA_Z_V2

        # Prediction
        self._last_u_bar_pred = self.prediction_head(out[:, 0, :])

        # Gate
        if prev_pred_error is not None:
            gate = self._compute_gate(prev_pred_error)
            dz_cfc = dz_cfc * gate

        # Schema decay
        z_schema = self._compute_z_schema(schema_stats, device)
        decay_rate = torch.sigmoid(self.decay_logit) * self.MAX_DECAY_RATE
        dt_factor = 1.0 - torch.exp(-ts / 10.0)
        decay_term = decay_rate * (z_prev - z_schema) * dt_factor
        dz = dz_cfc - decay_term

        plasticity = torch.ones(B, 1, device=device)
        return dz, plasticity, h_new

    def decode_knobs(self, z):
        return torch.sigmoid(z[:, :KNOB_DIM])


# ===================================================================
# DirectCfCWrapper (inference)
# ===================================================================
class DirectCfCWrapper:
    """
    Inference wrapper. Maintains z, u_bar, knobs, prediction error, schema.

    Usage:
      wrapper = DirectCfCWrapper(model, device="cuda")
      knobs = wrapper.step(signals_16dim, dt=1.0)
      # ... after episode boundary:
      wrapper.end_episode()
    """

    def __init__(self, model, device="cpu", ema_alpha=EMA_ALPHA_EVIDENCE):
        self.model = model
        self.device = device
        self.ema_alpha = ema_alpha
        self.model.to(device)
        self.schema_stats: Optional[np.ndarray] = None
        self.reset()

    def reset(self):
        """Reset per-episode state. Schema persists."""
        self.z = np.zeros(Z_DIM, dtype=np.float32)
        self.knobs = Knobs(cautiousness=0.5, clarification_tendency=0.5, directness=0.5)
        self.u_bar = np.zeros(SIGNAL_DIM, dtype=np.float32)
        self.model.reset(batch_size=1, device=torch.device(self.device))
        self._prev_pred_error: Optional[np.ndarray] = None
        self._next_u_bar_pred_prev = None
        self._ep_u_bars = []
        self._ep_knobs = []
        self._ep_outcomes = []
        self._ep_pred_errors = []

    def step(self, signals: np.ndarray, dt: float = 1.0) -> Knobs:
        """Process one signal vector. Returns updated knobs."""
        alpha_dt = min(self.ema_alpha * float(dt), 0.95)
        self.u_bar = (1.0 - alpha_dt) * self.u_bar + alpha_dt * signals

        self.model.eval()
        with torch.no_grad():
            u_t = torch.tensor(self.u_bar, dtype=torch.float32, device=self.device).unsqueeze(0)
            z_t = torch.tensor(self.z, dtype=torch.float32, device=self.device).unsqueeze(0)
            dt_t = torch.tensor([[[float(dt)]]], dtype=torch.float32, device=self.device)

            prev_err_t = None
            if self._prev_pred_error is not None:
                prev_err_t = torch.tensor(
                    self._prev_pred_error, dtype=torch.float32, device=self.device
                ).unsqueeze(0)

            schema_t = None
            if self.schema_stats is not None:
                schema_t = torch.tensor(
                    self.schema_stats, dtype=torch.float32, device=self.device
                ).unsqueeze(0)

            dz, _, _ = self.model.forward(u_t, dt_t, z_t,
                                          prev_pred_error=prev_err_t,
                                          schema_stats=schema_t)

            if self.model._last_u_bar_pred is not None:
                self._next_u_bar_pred = self.model._last_u_bar_pred[0].cpu().numpy()
            else:
                self._next_u_bar_pred = None

        # Update prediction error
        if hasattr(self, '_next_u_bar_pred_prev') and self._next_u_bar_pred_prev is not None:
            self._prev_pred_error = np.abs(self._next_u_bar_pred_prev - self.u_bar)
            self._ep_pred_errors.append(float(np.mean(self._prev_pred_error)))
        self._next_u_bar_pred_prev = getattr(self, '_next_u_bar_pred', None)

        # Apply dz
        dz_np = dz[0].cpu().numpy()
        z_next = self.z + dz_np
        z_next = np.clip(z_next, -CfCIdentityNet.Z_RANGE_V2, CfCIdentityNet.Z_RANGE_V2)

        with torch.no_grad():
            z_next_t = torch.tensor(z_next, dtype=torch.float32, device=self.device).unsqueeze(0)
            knobs_t = self.model.decode_knobs(z_next_t)
        knobs_arr = knobs_t[0].cpu().numpy()

        self.z = z_next
        self.knobs = knobs_from_array(knobs_arr)

        self._ep_u_bars.append(self.u_bar.copy())
        self._ep_knobs.append(knobs_arr.copy())
        self._ep_outcomes.append(float(signals[2]))

        return self.knobs

    def end_episode(self, schema_ema_alpha: float = 0.1):
        """Consolidate episode statistics into schema (PFC consolidation)."""
        if len(self._ep_u_bars) == 0:
            return

        mean_u_bar = np.mean(self._ep_u_bars, axis=0)
        mean_knobs = np.mean(self._ep_knobs, axis=0)
        error_rate = float(np.mean([1.0 - o for o in self._ep_outcomes]))
        mean_pred_err = float(np.mean(self._ep_pred_errors)) if self._ep_pred_errors else 0.0

        new_stats = np.concatenate([
            mean_u_bar, mean_knobs,
            np.array([error_rate, mean_pred_err], dtype=np.float32),
        ]).astype(np.float32)

        if self.schema_stats is None:
            self.schema_stats = new_stats
        else:
            self.schema_stats = (1.0 - schema_ema_alpha) * self.schema_stats + schema_ema_alpha * new_stats

        self._ep_u_bars = []
        self._ep_knobs = []
        self._ep_outcomes = []
        self._ep_pred_errors = []
        self._prev_pred_error = None
        self._next_u_bar_pred_prev = None

    def get_knobs(self) -> np.ndarray:
        return np.array([
            self.knobs.cautiousness, self.knobs.clarification_tendency,
            self.knobs.directness, self.knobs.intellectual_humility,
            self.knobs.empathy, self.knobs.assertiveness,
            self.knobs.explanation_depth, self.knobs.adaptability,
        ], dtype=np.float32)

    def get_knobs_dict(self) -> dict:
        """Returns knobs as {name: value} dict — convenient for steering."""
        k = self.get_knobs()
        return {name: float(k[i]) for i, name in enumerate(KNOB_NAMES)}

    def get_state(self) -> np.ndarray:
        return self.z.copy()


# ===================================================================
# Convenience: load the full system in one call
# ===================================================================
def load_identity_system(checkpoint_path: str, device: str = "cpu") -> DirectCfCWrapper:
    """
    Load trained CfC identity system from checkpoint.

    Returns a DirectCfCWrapper ready for inference:
      wrapper = load_identity_system("cfc_v2_identity.pt", device="cuda")
      knobs = wrapper.step(signals, dt=1.0)
    """
    model = CfCIdentityNet()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    wrapper = DirectCfCWrapper(model, device=device)
    print(f"Loaded CfC identity system ({sum(p.numel() for p in model.parameters()):,} params)")
    print(f"  8 knobs: {', '.join(KNOB_NAMES)}")
    print(f"  16 signals: {', '.join(SIGNAL_NAMES[:4])}... + 12 more")
    print(f"  Device: {device}")
    return wrapper


# ===================================================================
# Helper: build signal vector from named values
# ===================================================================
def make_signals(**kwargs) -> np.ndarray:
    """
    Build a 16-dim signal vector from named signal values.
    Unspecified signals default to 0.

    Example:
      sigs = make_signals(overconfidence=0.8, outcome=0.0, stakes=0.7)
    """
    idx = {name: i for i, name in enumerate(SIGNAL_NAMES)}
    sigs = np.zeros(SIGNAL_DIM, dtype=np.float32)
    for name, val in kwargs.items():
        if name not in idx:
            raise ValueError(f"Unknown signal: {name}. Valid: {SIGNAL_NAMES}")
        sigs[idx[name]] = float(val)
    return sigs
