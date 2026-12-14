"""Experiment configuration.

A YAML file maps one-to-one onto these dataclasses. Unknown keys are an error, so a typo or
a stale key cannot silently become a no-op. Runs trained before the merge with ``regstab``
carry a different config layout; :mod:`sysid.legacy` converts those for evaluation.

Model arms (``model.type`` / ``model.certificate`` / ``train.method``):

=========================  ==============  =========================================
arm                        certificate     training
=========================  ==============  =========================================
regional, direct           ``regional``    ``direct``: Γ(θ̂), unconstrained Adam
regional, interior point   ``regional``    ``interior_point``: barrier + repair + MaxS
global (baseline)          ``global``      ``direct`` or ``interior_point``
unconstrained              ``none``        free matrices, plain Adam
LSTM                       --              ``model.type: lstm``
S4D (deep diagonal SSM)    --              ``model.type: ssm`` (``model.ssm``)
=========================  ==============  =========================================
"""

from __future__ import annotations

import dataclasses
import logging
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

import yaml

logger = logging.getLogger(__name__)

MODEL_TYPES = ("drn", "lstm", "ssm", "ren")
CERTIFICATES = ("regional", "global", "none")
TRAIN_METHODS = ("direct", "interior_point")
INIT_METHODS = ("esn", "identity", "random")


@dataclass
class DataConfig:
    path: str = ""
    inputs: List[str] = field(default_factory=lambda: ["u"])
    outputs: List[str] = field(default_factory=lambda: ["y"])
    normalization: str = "scale_only"  # scale_only | standard | none
    sampling_time: float = 0.05  # identity init (Euler A, B) and evaluation excitation
    sequence_length: Optional[int] = None  # training windows; None = full trajectories
    stride: Optional[int] = None  # None = sequence_length
    batch_size: int = 32
    washout: int = 0  # steps excluded from the converging loss (unknown x0)
    diverging: bool = False  # also train on <split>_div (x0 = 0, no washout)
    diverging_batch_size: int = 8
    diverging_weight: float = 1.0
    diverging_loss: str = "relative"  # relative (Σ‖ŷ-y‖²/Σ‖y‖² per trajectory) | mse
    # joint: a random diverging minibatch is added to the loss of every converging step.
    # separate: after the converging pass, one optimizer step per diverging minibatch.
    diverging_steps: str = "joint"
    # False: <path>/test[_div] is never opened and no test evaluation runs; the run reports
    # validation only (e.g. a hyperparameter search that holds the test set out until one
    # final evaluation).
    load_test: bool = True


@dataclass
class ScalarParam:
    init: Union[float, str] = 1.0  # a number, or "max_input" for s (max ‖u_k‖ in train)
    trainable: bool = True


@dataclass
class SsmConfig:
    """S4D baseline (``model.type: ssm``, :class:`sysid.models.S4D`)."""

    width: int = 64  # H, channels of the residual stream
    state_size: int = 64  # N per channel (even: N/2 complex modes)
    num_layers: int = 4
    dt_min: float = 1e-3  # log-uniform initial step size of each channel
    dt_max: float = 1e-1
    a_real: str = "exp"  # exp: Re(A) < 0 (stable) | free
    norm: str = "none"  # none | prenorm | postnorm (LayerNorm)
    dropout: float = 0.0


@dataclass
class RenConfig:
    """C-REN baseline (``model.type: ren``, :class:`sysid.models.ContractingREN`): acyclic
    contracting REN, direct parametrization; its state dimension is ``model.nx``."""

    nv: int = 32  # q, neurons of the equilibrium layer
    activation: str = "tanh"  # tanh | relu
    alpha_bar: float = 1.0  # contraction-rate bound (1 = the paper's C-REN)
    eps: float = 1e-3  # ε in H = XᵀX + εI
    init_a: float = 0.99  # A = init_a·I for init.method identity


@dataclass
class ModelConfig:
    type: str = "drn"  # drn | lstm | ssm | ren
    certificate: str = "regional"  # regional | global | none (drn only)
    nx: int = 2
    nz: int = 20
    alpha: ScalarParam = field(default_factory=lambda: ScalarParam(0.99, True))
    s: ScalarParam = field(default_factory=lambda: ScalarParam("max_input", True))
    eps: float = 1e-6  # Cayley margin (direct parametrization)
    hidden_size: int = 32  # lstm
    num_layers: int = 1  # lstm
    ssm: SsmConfig = field(default_factory=SsmConfig)  # ssm
    ren: RenConfig = field(default_factory=RenConfig)  # ren (state dimension: nx)


@dataclass
class EsnInit:
    restarts: int = 10
    ridge: float = 1e-8  # relative to the state energy
    scale: Union[float, List[float]] = field(default_factory=lambda: [0.01, 1.0])


@dataclass
class IdentityInit:
    """Identity initialization, see :func:`sysid.training.init.identity_init` (free matrices)
    and :func:`sysid.training.init.identity_init_direct` (direct parametrization)."""

    a_scale: float = 1.0  # last row of the continuous-time companion A is -a_scale * U(0, 1)
    b2_std: float = 0.1
    c2_std: float = 1.0
    d21_std: float = 1.0
    # certified models: if the draw violates the LMIs, solve MaxS with D21 free
    bootstrap: bool = True
    # direct parametrization: start from a certificate at this fraction of the largest s, an
    # interior point (at the largest s, Γ⁻¹ puts z far out where h = z/√(1+z²) saturates)
    direct_s_fraction: float = 0.9


@dataclass
class InitConfig:
    method: str = "esn"  # esn | identity | random
    esn: EsnInit = field(default_factory=EsnInit)
    identity: IdentityInit = field(default_factory=IdentityInit)


@dataclass
class RegTerm:
    measure: str
    weight: float = 0.0


@dataclass
class RegularizationConfig:
    """Size penalties on the certificate (direct parametrization only)."""

    form: str = "inverse_square"  # inverse_square | neg_log
    input: RegTerm = field(default_factory=lambda: RegTerm("s"))
    output: RegTerm = field(default_factory=lambda: RegTerm("trace"))


@dataclass
class InteriorPointConfig:
    """Log-det barrier schedule of the interior-point method."""

    barrier_weight: float = 1e-3
    barrier_decay: float = 0.1  # multiplies the weight whenever the learning rate drops
    min_barrier_weight: float = 1e-7  # training stops once the weight reaches it


@dataclass
class TrainConfig:
    method: str = "direct"  # direct | interior_point
    epochs: int = 500
    lr: float = 1e-3
    weight_decay: float = 0.0
    grad_clip: Optional[float] = 1.0
    lr_patience: int = 20
    lr_factor: float = 0.5
    min_lr: float = 1e-6
    early_stopping_patience: int = 100
    # Validation quantity that drives the LR schedule and the best checkpoint:
    # conv = converging MSE only; total = conv + diverging_weight·div loss + size penalties.
    monitor: str = "total"
    interior_point: InteriorPointConfig = field(default_factory=InteriorPointConfig)
    # Graceful stops, checked after every epoch; the best checkpoint is still restored and
    # saved. max_time_sec: wall-clock budget of the training loop (a safety limit next to
    # epochs). stop_file: stop once this file exists (an external pruner can write it).
    max_time_sec: Optional[float] = None
    stop_file: Optional[str] = None
    # Direct method only, off by default: a linear-algebra failure in a training step or in the
    # validation (e.g. the Cholesky factor of I - UUᵀ in Γ), or non-finite parameters after a
    # step, restores the last parameters whose forward pass succeeded (and Adam's state) and
    # halves the learning rate instead of aborting the run. Gives up after 30 failures in a
    # row. Logs fit/recoveries.
    recover_linalg: bool = False
    # Post-training MaxS (training.postprocess.maximize_certificate) for regional certificates.
    # Off keeps the trained certificate as it is (no fit/s_trained, fit/s_gain). For models
    # whose MaxS SDP is too large: at nx 64 / nz 256 the unit-ball MaxS has ~16.6k scalar
    # variables and 257 matrix cones; cvxpy compiles it for ~6 min and MOSEK then ends the
    # process (rc 1, no traceback) before the model is saved.
    post_maxs: bool = True
    # MLflow figures progress/ (sysid.training.progress): validation predictions of the first
    # progress_trajectories trajectories after the initialization, at about progress_snapshots
    # evenly spaced epochs and for the best model.
    progress_figures: bool = True
    progress_trajectories: int = 2
    progress_snapshots: int = 10
    # DRN models on the CPU only (needs numba): the initialization, the training steps and the
    # per-epoch validation use the compiled rollout of sysid.models.fast_rollout, a forward
    # loop and a hand-written backward pass (same outputs and gradients as the reference up to
    # rounding; 10-40x faster for small DRNs). The evaluation after training always uses the
    # reference rollout. Off keeps the reference everywhere.
    fast_rollout: bool = False
    # ReDo (sysid.training.redo), DirectDRN only, off at 0: every redo_every epochs, re-draw the
    # dead-zone channels whose input v_i lies in the dead band [-1, 1] on at least this share of
    # the training samples. Their output and their gradients are zero there, so they cannot
    # recover on their own. The certificate is kept, and at 1.0 also the output on the training
    # data; below 1.0 channels that are rarely active are reset as well, which can raise the
    # loss. Not checked after the last epoch: redo_every must be smaller than epochs. Logs
    # fit/redo_redrawn, fit/redo_failed and fit/redo_dormant_share (last check).
    redo_dormant_frac: float = 0.0
    redo_every: int = 100


@dataclass
class EvalConfig:
    """Evaluation after training (and by ``scripts/evaluate.py``)."""

    enabled: bool = True
    padding: int = 500  # zero-input steps (N_z) appended for the escape test
    eps: float = 0.1  # returned to rest: ‖ŷ_k - ŷ⁰_k‖ ≤ eps (normalized) over the tail window
    tail_window: int = 100  # last steps of the zero-input tail checked (at most padding)
    factors: List[float] = field(
        default_factory=lambda: [1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0])
    n_verification: int = 20  # trajectories per factor in the violation sweeps
    plot_horizon: int = 400  # steps per window of the zoomed figures (and the training progress)


@dataclass
class MlflowConfig:
    enabled: bool = True
    tracking_uri: Optional[str] = None
    experiment: str = "sysid"
    run_name: Optional[str] = None


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    init: InitConfig = field(default_factory=InitConfig)
    regularization: RegularizationConfig = field(default_factory=RegularizationConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    mlflow: MlflowConfig = field(default_factory=MlflowConfig)
    seed: int = 0
    device: str = "cpu"
    output_dir: str = "outputs"

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def validate(self) -> "Config":
        m, t, d = self.model, self.train, self.data
        _choice("model.type", m.type, MODEL_TYPES)
        _choice("model.certificate", m.certificate, CERTIFICATES)
        _choice("train.method", t.method, TRAIN_METHODS)
        _choice("init.method", self.init.method, INIT_METHODS)
        _choice("train.monitor", t.monitor, ("conv", "total"))
        _choice("data.diverging_loss", d.diverging_loss, ("relative", "mse"))
        _choice("data.diverging_steps", d.diverging_steps, ("joint", "separate"))
        if m.type == "drn" and t.method == "interior_point":
            if m.certificate == "none":
                raise ValueError("train.method 'interior_point' needs a certificate "
                                 "(regional or global); use 'direct' for certificate 'none'")
            if self.init.method not in ("identity", "esn"):
                raise ValueError("train.method 'interior_point' starts from init.method "
                                 "'identity' or 'esn' (the barrier needs a feasible start)")
        if t.recover_linalg and t.method != "direct":
            raise ValueError("train.recover_linalg is for train.method 'direct' (the interior-"
                             "point method has its own repair and rollback)")
        if t.max_time_sec is not None and t.max_time_sec < 0:
            raise ValueError(f"train.max_time_sec must be >= 0, got {t.max_time_sec}")
        if t.fast_rollout and m.type != "drn":
            raise ValueError(f"train.fast_rollout is for model.type 'drn', not {m.type!r}")
        if not 0.0 <= t.redo_dormant_frac <= 1.0 or t.redo_every < 1:
            raise ValueError("need 0 <= train.redo_dormant_frac <= 1 and train.redo_every >= 1, "
                             f"got {t.redo_dormant_frac} and {t.redo_every}")
        if t.redo_dormant_frac > 0 and (m.type != "drn" or m.certificate == "none"
                                        or t.method != "direct"):
            raise ValueError("train.redo_dormant_frac is for the DirectDRN (model.type 'drn' "
                             "with a certificate, train.method 'direct')")
        # (the CPU requirement is checked when training starts: a saved config is validated
        # again on reload, e.g. for an evaluation on another device)
        if not 0.0 < self.init.identity.direct_s_fraction <= 1.0:
            raise ValueError("init.identity.direct_s_fraction must lie in (0, 1], got "
                             f"{self.init.identity.direct_s_fraction}")
        if m.type == "lstm" and self.init.method != "random":
            raise ValueError("model.type 'lstm' uses init.method 'random' (PyTorch's default)")
        if (self.evaluation.plot_horizon < 1 or t.progress_trajectories < 0
                or t.progress_snapshots < 0):
            raise ValueError("evaluation.plot_horizon must be >= 1 and "
                             "train.progress_trajectories, train.progress_snapshots >= 0")
        if self.evaluation.tail_window < 1:
            raise ValueError("evaluation.tail_window must be >= 1, got "
                             f"{self.evaluation.tail_window}")
        if m.type == "ren":
            if self.init.method not in ("identity", "random"):
                raise ValueError("model.type 'ren' uses init.method 'identity' (A = "
                                 "model.ren.init_a·I) or 'random'")
            _choice("model.ren.activation", m.ren.activation, ("tanh", "relu"))
            if not 0.0 < m.ren.alpha_bar <= 1.0 or m.ren.eps <= 0.0 or m.ren.nv < 1:
                raise ValueError("need 0 < model.ren.alpha_bar <= 1, model.ren.eps > 0 and "
                                 "model.ren.nv >= 1")
        if m.type == "ssm":
            if self.init.method != "random":
                raise ValueError("model.type 'ssm' uses init.method 'random' (S4D-Lin)")
            _choice("model.ssm.a_real", m.ssm.a_real, ("exp", "free"))
            _choice("model.ssm.norm", m.ssm.norm, ("none", "prenorm", "postnorm"))
            if m.ssm.state_size < 2 or m.ssm.state_size % 2:
                raise ValueError("model.ssm.state_size must be even and >= 2, "
                                 f"got {m.ssm.state_size}")
            if not 0.0 < m.ssm.dt_min <= m.ssm.dt_max:
                raise ValueError("need 0 < model.ssm.dt_min <= model.ssm.dt_max")
        if d.sequence_length is not None and d.washout >= d.sequence_length:
            raise ValueError(f"data.washout ({d.washout}) must be shorter than "
                             f"data.sequence_length ({d.sequence_length}): nothing left to fit")
        return self


def _choice(name: str, value: str, options) -> None:
    if value not in options:
        raise ValueError(f"{name} must be one of {options}, got {value!r}")


def _coerce(value: Any, hint: Any, where: str) -> Any:
    """Convert numeric strings to the annotated type.

    YAML 1.1 reads ``1e-3`` (no dot) as a string, which would otherwise reach the optimizer.
    """
    if not isinstance(value, str):
        return value
    args = typing.get_args(hint) or (hint,)
    for t in (int, float):
        if t in args:
            try:
                return t(value)
            except ValueError:
                pass
    if str in args or Any in args:
        return value
    if float in args or int in args:
        raise TypeError(f"{where}: expected a number, got {value!r}")
    return value


def _default(f: dataclasses.Field):
    if f.default_factory is not dataclasses.MISSING:
        return f.default_factory()
    return None if f.default is dataclasses.MISSING else f.default


# Keys that were removed but are still in the configs saved with older runs: dropped when
# loading (with a warning if they were set), so these runs keep loading.
REMOVED_KEYS: Dict[str, Set[str]] = {
    "config.evaluation": {"true_dynamics"},
}


def _build(cls, values: Any, where: str, base: Any = None):
    """Build ``cls`` from a mapping. Keys that are not given keep the value of ``base``
    (the enclosing default), so ``model: {s: {trainable: false}}`` keeps ``s.init``."""
    if dataclasses.is_dataclass(values):
        return values
    if not isinstance(values, dict):
        raise TypeError(f"{where}: expected a mapping, got {values!r}")
    removed = set(values) & REMOVED_KEYS.get(where, set())
    for key in sorted(k for k in removed if values[k] is not None):
        logger.warning("%s.%s was removed; ignoring its value %r", where, key, values[key])
    values = {k: v for k, v in values.items() if k not in removed}
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(values) - set(fields)
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {sorted(unknown)}; valid: {sorted(fields)}")
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for name, val in values.items():
        sub = hints[name] if dataclasses.is_dataclass(hints[name]) else None
        if sub:
            sub_base = getattr(base, name) if base is not None else _default(fields[name])
            kwargs[name] = _build(sub, val, f"{where}.{name}", sub_base)
        else:
            kwargs[name] = _coerce(val, hints[name], f"{where}.{name}")
    if base is not None:
        return dataclasses.replace(base, **kwargs)
    return cls(**kwargs)


def config_from_dict(d: Dict[str, Any]) -> Config:
    return _build(Config, d or {}, "config").validate()


def apply_overrides(d: Dict[str, Any], overrides: List[str]) -> Dict[str, Any]:
    """Apply ``a.b.c=value`` overrides (value parsed as YAML) to a nested dict."""
    for item in overrides or []:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override {item!r} is not of the form key=value")
        node = d
        *parents, leaf = key.strip().split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(raw)
    return d


def load_config(path: Union[str, Path], overrides: Optional[List[str]] = None) -> Config:
    d = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8")) or {}
    return config_from_dict(apply_overrides(d, overrides or []))
