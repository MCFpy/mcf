"""Device-based equivalent-weight bias adjustment for individual effects."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

try:
    import torch  # type: ignore[import]
except (ImportError, OSError):
    torch = None  # type: ignore[assignment]

from mcf import mcf_estimation_weighted_regression as mcf_ewr
from mcf.mcf_cuda import require_torch

if TYPE_CHECKING:
    from torch import Tensor
    from torch import device as TorchDevice
    from torch import dtype as TorchDType
    from mcf.mcf_bias_adjustment import BaData
else:
    Tensor = Any
    TorchDevice = Any
    TorchDType = Any


@dataclass(slots=True, kw_only=True)
class BaDataCuda:
    """Prepared blocks shared by all observations in the current prediction fold."""

    x_ba_train: Tensor | None
    prog_sc_train: Tensor | None
    prop_sc_train: Tensor | None
    x_ba_eval: Tensor | None
    prog_sc_eval: Tensor | None
    prop_sc_eval: Tensor | None
    weights_eval: Tensor | None
    device: TorchDevice
    n_train: int
    x_ba_eval_zero: bool
    prog_sc_eval_zero: bool
    prop_sc_eval_zero: bool
    zero_tol: float
    ridge_multipliers: tuple[float, ...] | None = None


def prepare_ba_data_cuda(ba_data: 'BaData', y_tune: NDArray[Any], *,
                         device: TorchDevice | str,
                         zero_tol: float = 1e-10,
                         ) -> BaDataCuda:
    """Transfer each distinct block once, preserving the transformed target values.

    y_tune remains accepted for compatibility but is not read or transferred.
    Ridge calibration uses stored construction-sample multipliers.
    """
    require_torch()
    converted: dict[int, Tensor] = {}

    def convert(block: NDArray[Any] | None) -> Tensor | None:
        """Reuse a transferred tensor when training and evaluation share a block."""
        if block is None:
            return None
        key = id(block)
        if key not in converted:
            converted[key] = torch.as_tensor(block, dtype=torch.float64, device=device)
        return converted[key]

    def is_zero(block: NDArray[Any] | None) -> bool:
        """Skip exactly zero blocks without rounding small target values to zero."""
        return block is None or bool(np.all(block == 0))

    training = (ba_data.x_ba_train, ba_data.prog_sc_train, ba_data.prop_sc_train)
    n_train = max((len(block) for block in training if block is not None), default=0)
    if any(len(block) != n_train for block in training if block is not None):
        raise ValueError('Bias-adjustment training blocks must have matching rows.')
    resolved_device = torch.empty(0, device=device).device
    return BaDataCuda(x_ba_train=convert(ba_data.x_ba_train),
                      prog_sc_train=convert(ba_data.prog_sc_train),
                      prop_sc_train=convert(ba_data.prop_sc_train),
                      x_ba_eval=convert(ba_data.x_ba_eval),
                      prog_sc_eval=convert(ba_data.prog_sc_eval),
                      prop_sc_eval=convert(ba_data.prop_sc_eval),
                      weights_eval=convert(ba_data.weights_eval),
                      device=resolved_device, n_train=n_train,
                      x_ba_eval_zero=is_zero(ba_data.x_ba_eval),
                      prog_sc_eval_zero=is_zero(ba_data.prog_sc_eval),
                      prop_sc_eval_zero=is_zero(ba_data.prop_sc_eval),
                      zero_tol=zero_tol,
                      ridge_multipliers=ba_data.ridge_multipliers,
                      )


def evaluation_mean_cuda(ba_data: BaDataCuda, *,
                          weights_eval: Tensor | None = None,
                          int_dtype: TorchDType | None = None,
                          prediction_index: int | None = None,
                          ) -> Tensor:
    """Reduce the current evaluation distribution once for all its treatments.

    For an IATE, select its transformed prediction row. No evaluation mean is
    cached on the shared fold data.
    """
    require_torch()
    if int_dtype is None:
        int_dtype = torch.float64
    device = ba_data.device
    train = (ba_data.x_ba_train, ba_data.prog_sc_train, ba_data.prop_sc_train)
    evaluation = (ba_data.x_ba_eval, ba_data.prog_sc_eval, ba_data.prop_sc_eval)
    zero = (ba_data.x_ba_eval_zero, ba_data.prog_sc_eval_zero, ba_data.prop_sc_eval_zero)
    if prediction_index is not None:
        means = [torch.ones(1, dtype=int_dtype, device=device)]
        for x_train, x_eval in zip(train, evaluation):
            if x_train is None:
                continue
            if (x_eval is None or x_eval.ndim != 2 or x_eval.shape[1] != x_train.shape[1]
                    or not 0 <= prediction_index < len(x_eval)):
                raise ValueError('IATE target must match the transformed prediction row.')
            means.append(x_eval[prediction_index].to(dtype=int_dtype))
        return torch.cat(means)
    if weights_eval is None:
        weights_eval = ba_data.weights_eval
    have_eval = any(block is not None for block in evaluation)
    blocks = evaluation if have_eval else train
    obs_eva = max((len(block) for block in blocks if block is not None), default=0)
    if not have_eval and weights_eval is not None and weights_eval.ndim == 1:
        obs_eva = weights_eval.shape[0]
    if weights_eval is None:
        eval_weights = None
        intercept = torch.tensor([1.0 if obs_eva else float('nan')],
                                  dtype=int_dtype, device=device)
    else:
        eval_weights = weights_eval.to(device=device, dtype=int_dtype)
        if eval_weights.ndim != 1 or eval_weights.shape[0] != obs_eva:
            raise ValueError('Bias-adjustment evaluation weights must have one entry per row.')
        eval_weights = eval_weights / eval_weights.sum()
        intercept = eval_weights.sum().reshape(1)
    means = [intercept]
    for x_train, x_eval, is_zero in zip(train, evaluation, zero):
        if x_train is None:
            continue
        if is_zero:
            mean = torch.zeros(x_train.shape[1], dtype=int_dtype, device=device)
        else:
            if x_eval.ndim != 2 or x_eval.shape != (obs_eva, x_train.shape[1]):
                raise ValueError('Bias-adjustment evaluation blocks must have matching rows '
                                 'and the same columns as their training blocks.')
            x_eval = x_eval.to(dtype=int_dtype)
            mean = x_eval.mean(dim=0) if eval_weights is None else eval_weights @ x_eval
        means.append(mean)
    return torch.cat(means)


def prepare_ba_training_cuda(ba_data: 'BaData', y_tune: NDArray[Any], *,
                             device: TorchDevice | str, zero_tol: float = 1e-10) -> BaDataCuda:
    """Transfer donor blocks and fitted ridge parameters without retaining prediction rows."""
    train = replace(ba_data, x_ba_eval=None, prog_sc_eval=None, prop_sc_eval=None,
                    weights_eval=None)
    return prepare_ba_data_cuda(train, y_tune, device=device, zero_tol=zero_tol)


def prepare_ba_batches_cuda(ba_data: 'BaData', y_tune: NDArray[Any], *,
                            device: TorchDevice | str, zero_tol: float = 1e-10,
                            prepared: BaDataCuda | None = None,
                            ) -> tuple[Callable[[slice], BaDataCuda], int]:
    """Share resident donor blocks and build a loader for this chunk's prediction targets."""
    if prepared is None:
        prepared = prepare_ba_training_cuda(ba_data, y_tune, device=device, zero_tol=zero_tol)
    resident = {id(block): tensor for block, tensor in (
        (ba_data.x_ba_train, prepared.x_ba_train), (ba_data.prog_sc_train, prepared.prog_sc_train),
        (ba_data.prop_sc_train, prepared.prop_sc_train)) if block is not None}
    targets = (ba_data.x_ba_eval, ba_data.prog_sc_eval, ba_data.prop_sc_eval)
    unique = {id(block): block for block in targets if block is not None}
    bytes_per_row = 8 * sum(block.shape[1] for key, block in unique.items() if key not in resident)

    def load(rows: slice) -> BaDataCuda:
        """Reuse training views and transfer only the distinct target blocks in these rows."""
        selected = {key: (resident[key][rows] if key in resident else
                          torch.as_tensor(block[rows], device=prepared.device, dtype=torch.float64))
                    for key, block in unique.items()}
        x, prog, prop = (selected.get(id(block)) for block in targets)
        # Individual targets use their transformed row; zero-block mean shortcuts are unnecessary.
        return replace(prepared, x_ba_eval=x, prog_sc_eval=prog, prop_sc_eval=prop,
                       x_ba_eval_zero=x is None, prog_sc_eval_zero=prog is None,
                       prop_sc_eval_zero=prop is None)

    return load, bytes_per_row


def select_ba_targets_cuda(ba_data: BaDataCuda,
                           rows: NDArray[np.integer] | tuple[np.integer, ...],
                           ) -> BaDataCuda:
    """Align prediction targets with a CUDA batch while sharing the training tensors."""
    indices = torch.as_tensor(rows, dtype=torch.int64, device=ba_data.device)

    def select(block: Tensor | None) -> Tensor | None:
        """Select only prediction rows; the outcome-sample arrays stay unchanged."""
        return None if block is None else block.index_select(0, indices)

    return replace(ba_data, x_ba_eval=select(ba_data.x_ba_eval),
                    prog_sc_eval=select(ba_data.prog_sc_eval),
                    prop_sc_eval=select(ba_data.prop_sc_eval), weights_eval=None)


def ba_workspace_bytes_cuda(n_y: int, n_columns: int, *,
                             ridge: bool = True,
                             cv_k: int = 5,
                             ) -> int:
    """Reserve conservative local float64 workspace, excluding prepared blocks.

    n_y is the largest local donor support. n_columns includes the intercept.
    The bound covers row selections, design
    centring, factors, and inverse checks for one final regression. ridge and
    cv_k remain accepted for compatibility; prediction no longer performs CV.
    This is a prediction-batch planning estimate, not an allocation guarantee.
    """
    return 8 * (6 * n_y * n_columns + 6 * n_columns**2 + 4 * n_y)


def _project_to_simplex_cuda(weights: Tensor, total: Tensor) -> Tensor:
    """Apply the CPU simplex projection in the requested output precision."""
    if bool((total <= 0).item()):
        return weights
    ordered = torch.sort(weights, descending=True).values
    cumulative = torch.cumsum(ordered, dim=0) - total
    ranks = torch.arange(1, weights.numel() + 1, device=weights.device)
    # NumPy promotes its float32 numerator divided by int64 ranks to float64.
    threshold = cumulative.to(torch.float64) / ranks
    positive = torch.nonzero(ordered.to(torch.float64) - threshold > 0, as_tuple=True)[0]
    if positive.numel():
        theta = threshold[positive[-1]]
    else:
        theta = (ordered.sum().to(torch.float64) - total) / weights.numel()
    return (weights - theta.to(weights.dtype)).clamp_min(0)


def bias_correction_wregr_cuda(weights: Tensor, y_dat: Tensor, ba_data: BaDataCuda, *,
                                int_dtype: TorchDType | None = None,
                                out_dtype: TorchDType | None = None,
                                pos_weights_only: bool = False,
                                w_index: Tensor | None = None,
                                zero_tol: float = 1e-10,
                                ridge: bool = True,
                                cv_k: int = 5,
                                treatment_index: int = 0,
                                evaluation_mean: Tensor | None = None,
                                ) -> Tensor:
    """Apply the CPU BA estimator to tensors on their existing device.

    Scale the construction-sample multiplier by local mean slope variance.
    y_dat and cv_k remain accepted for compatibility; neither is used here.
    """
    require_torch()
    if int_dtype is None:
        int_dtype = torch.float64
    if out_dtype is None:
        out_dtype = torch.float64
    if zero_tol != ba_data.zero_tol:
        raise ValueError('Prepare bias-adjustment data again when changing zero_tol.')
    nonzero = weights.abs() > zero_tol
    obs = int(nonzero.sum().item())
    blocks = [torch.ones((obs, 1), dtype=torch.float64, device=weights.device)]
    for block in (ba_data.x_ba_train, ba_data.prog_sc_train, ba_data.prop_sc_train):
        if block is not None:
            rows = block[nonzero] if w_index is None else block[w_index[nonzero]]
            blocks.append(rows)
    regr_train = torch.cat(blocks, dim=1)
    no_eval = all(block is None for block in
                  (ba_data.x_ba_eval, ba_data.prog_sc_eval, ba_data.prop_sc_eval))
    mean_given = evaluation_mean is not None
    if not mean_given and no_eval and ba_data.weights_eval is not None:
        if ba_data.weights_eval.ndim != 1 or ba_data.weights_eval.shape[0] != obs:
            raise ValueError('Bias-adjustment evaluation weights must have one entry per row.')
    if evaluation_mean is None:
        evaluation_mean = evaluation_mean_cuda(ba_data, int_dtype=int_dtype)
    regr_eval = evaluation_mean.to(device=weights.device, dtype=int_dtype).clone()
    if regr_eval.ndim != 1 or regr_eval.shape[0] != regr_train.shape[1]:
        raise ValueError('Bias-adjustment evaluation mean must match the full regressor design.')
    if not mean_given and no_eval and ba_data.weights_eval is None:
        regr_eval[0] = 1.0 if obs else float('nan')
    fit_weights = weights[nonzero].to(dtype=int_dtype)
    if obs > 0 and regr_train.shape[1] > 1:
        keep = torch.cat((torch.ones(1, dtype=torch.bool, device=weights.device),
                           regr_train[:, 1:].amax(dim=0) - regr_train[:, 1:].amin(dim=0) > 0))
        regr_train = regr_train[:, keep].to(dtype=int_dtype)
        regr_eval = regr_eval[keep]
        center_weights = fit_weights.abs()
        center_weights = center_weights / center_weights.sum()
        center = center_weights @ regr_train[:, 1:]
        regr_train[:, 1:] -= center
        regr_eval[1:] -= center * regr_eval[0]
    if ridge:
        if bool((fit_weights < 0.0).any().item()):
            if bool((fit_weights > 0.0).any().item()):
                raise ValueError('Ridge bias adjustment requires fitting weights with a common '
                                 'sign. Mixed-sign IV weights require separate handling.')
            fit_weights = -fit_weights
        weight_scale = fit_weights.abs().sum()
        if bool((weight_scale > zero_tol).item()):
            fit_weights = fit_weights / weight_scale
        multipliers = ba_data.ridge_multipliers
        if multipliers is None:
            raise ValueError('Retrain the forest to calibrate bias-adjustment ridge penalties '
                             'on the construction sample.')
        if (not isinstance(treatment_index, (int, np.integer))
                or not 0 <= treatment_index < len(multipliers)):
            raise ValueError('Bias-adjustment ridge penalty needs a valid treatment index.')
        multiplier = multipliers[treatment_index]
        if not np.isfinite(multiplier) or multiplier < 0:
            raise ValueError('Bias-adjustment ridge multipliers must be finite and nonnegative.')
        n_slopes = regr_train.shape[1] - 1
        if n_slopes:
            slopes = regr_train[:, 1:].to(dtype=int_dtype)
            local_scale = torch.einsum('i,ij,ij->', fit_weights, slopes, slopes) / n_slopes
            best_lam = float(multiplier * local_scale.item())
        else:
            best_lam = 0.0
        weights_ba, _ = mcf_ewr.ridge_equivalent_weights_for_mean_cuda(
            regr_train, fit_weights, best_lam, y=None, x_eval=regr_eval,
            int_dtype=int_dtype, out_dtype=out_dtype, weights_eval=None,
            not_penalize_first_k=1, return_residuals=False)
    else:
        weights_ba, _ = mcf_ewr.wls_equivalent_weights_for_mean_cuda(
            regr_train, fit_weights, y=None, x_eval=regr_eval, int_dtype=int_dtype,
            out_dtype=out_dtype, weights_eval=None, return_residuals=False)
    weights_ba = weights_ba.reshape(-1)
    total = weights_ba.sum()
    if pos_weights_only and bool((weights_ba < 0.0).any().item()):
        weights_ba = _project_to_simplex_cuda(weights_ba, total)
    if bool((total.abs() > zero_tol).item()):
        weights_ba *= weights.sum() / total
    result = torch.zeros_like(weights, dtype=weights_ba.dtype)
    result[nonzero] = weights_ba
    return result
