"""
Created on Thu Dec 18 08:28:42 2025.

-*- coding: utf-8 -*-
@author: MLechner

Functions for obtaining weights from OLS and ridge regression. Used in bias
adjustment and treatment versions.

"""
from __future__ import annotations

from typing import Any, TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray, DTypeLike
from scipy.linalg import cho_solve, get_lapack_funcs

try:
    import torch  # type: ignore[import]
except (ImportError, OSError):
    torch = None  # type: ignore[assignment]

from mcf.mcf_cuda import require_torch

if TYPE_CHECKING:
    from torch import Tensor
    from torch import dtype as TorchDType
else:
    Tensor = Any
    TorchDType = Any

type ArrayLike = NDArray[Any] | None
type TensorLike = Tensor | None


# Relative numerical cutoff, shared by fitting, cross-validation, CPU and CUDA.
# The precision floor additionally accounts for matrix size in single precision.
_REGRESSION_RCOND = 1e-12


def _regression_factor(a: NDArray[np.floating],
                       ) -> tuple[NDArray[np.floating] | None, NDArray[np.floating] | None]:
    """Return a reliable Cholesky factor or a truncated symmetric pseudoinverse.

    Accept Cholesky only if the estimated reciprocal 1-norm condition number
    exceeds max(1e-12, p * eps). Use that same relative singular-value cutoff
    for the pseudoinverse. Check the actual system, including any ridge penalty.
    """
    cutoff = max(_REGRESSION_RCOND, a.shape[0] * np.finfo(a.dtype).eps)
    norm_a = float(np.abs(a).sum(axis=0).max())
    if not np.isfinite(norm_a):
        raise np.linalg.LinAlgError('Regression system has a non-finite matrix norm.')

    potrf, pocon = get_lapack_funcs(('potrf', 'pocon'), (a,))
    chol, info = potrf(a, lower=True, clean=True)
    if info < 0:
        raise np.linalg.LinAlgError('Invalid argument in regression Cholesky factorization.')
    if info == 0:
        # POCON reuses the factor and estimates conditioning without forming an inverse.
        rcond, info = pocon(chol, norm_a, uplo='L')
        if info == 0 and np.isfinite(rcond) and rcond > cutoff:
            return chol, None

    return None, np.linalg.pinv(a, rcond=cutoff, hermitian=True)


def _regression_factor_blocks(a: NDArray[np.floating],
                              block_indices: tuple[NDArray[np.integer], ...],
                              ) -> tuple[NDArray[np.floating] | None,
                                         NDArray[np.floating] | None]:
    """Factor verified independent blocks with the full-system conditioning policy."""
    cutoff = max(_REGRESSION_RCOND, a.shape[0] * np.finfo(a.dtype).eps)
    norm_a = float(np.abs(a).sum(axis=0).max())
    if not np.isfinite(norm_a):
        raise np.linalg.LinAlgError('Regression system has a non-finite matrix norm.')

    potrf, pocon = get_lapack_funcs(('potrf', 'pocon'), (a,))
    chol = np.zeros_like(a, order='F')
    for block in block_indices:
        selector = np.ix_(block, block)
        block_chol, info = potrf(a[selector], lower=True, clean=True)
        if info < 0:
            raise np.linalg.LinAlgError('Invalid argument in regression Cholesky factorization.')
        if info > 0:
            return None, _regression_pinv_blocks(a, block_indices, cutoff)
        chol[selector] = block_chol

    # Keep the original column order and full-matrix condition estimate.
    rcond, info = pocon(chol, norm_a, uplo='L')
    if info == 0 and np.isfinite(rcond) and rcond > cutoff:
        return chol, None

    return None, _regression_pinv_blocks(a, block_indices, cutoff)


def _regression_pinv_blocks(a: NDArray[np.floating],
                            block_indices: tuple[NDArray[np.integer], ...],
                            rcond: float | np.floating,
                            ) -> NDArray[np.floating]:
    """Invert verified blocks with one global cutoff and conservative dense fallbacks."""
    parts = []
    for block in block_indices:
        try:
            values, vectors = np.linalg.eigh(a[np.ix_(block, block)])
        except np.linalg.LinAlgError:
            return np.linalg.pinv(a, rcond=rcond, hermitian=True)
        if not np.all(np.isfinite(values)) or not np.all(np.isfinite(vectors)):
            return np.linalg.pinv(a, rcond=rcond, hermitian=True)
        signs = np.sign(values)
        singular = np.abs(values)
        order = np.argsort(singular)[::-1]
        parts.append((block, singular[order], signs[order], vectors[:, order]))

    largest = max(np.max(part[1]) for part in parts)
    # Preserve NumPy's cutoff promotion and strict singular-value comparison.
    cutoff = np.asarray(rcond)[..., None] * np.asarray(largest)[..., None]
    # This diagnostic must not introduce underflow errors absent from dense pinv.
    with np.errstate(under='ignore'):
        rounding_band = (a.shape[0] * np.finfo(a.dtype).eps) * largest
        ambiguous = any(np.any(np.abs(part[1] - cutoff) <= rounding_band) for part in parts)
    if ambiguous:
        return np.linalg.pinv(a, rcond=rcond, hermitian=True)

    inverse = np.zeros_like(a)
    for block, singular, signs, vectors in parts:
        large = singular > cutoff
        try:
            with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
                singular = np.divide(1, singular, where=large, out=singular)
                singular[~large] = 0
                value = (vectors * signs) @ (singular[:, None] * vectors.T)
        except FloatingPointError:
            return np.linalg.pinv(a, rcond=rcond, hermitian=True)
        if not np.all(np.isfinite(singular)) or not np.all(np.isfinite(value)):
            return np.linalg.pinv(a, rcond=rcond, hermitian=True)
        inverse[np.ix_(block, block)] = value

    return inverse


def _regression_factor_cuda(a: Tensor,
                            ) -> tuple[Tensor | None, Tensor | None]:
    """Use the CPU cutoff policy for a symmetric regression system on its device.

    PyTorch has no POCON wrapper. Obtain the inverse 1-norm from the Cholesky
    factor; this needs an additional p-by-p temporary and more work than POCON.
    Do not add diagonal jitter, which would change the requested ridge penalty.
    """
    require_torch()
    cutoff = max(_REGRESSION_RCOND, a.shape[0] * torch.finfo(a.dtype).eps)
    if not bool(torch.isfinite(a).all().item()):
        raise torch.linalg.LinAlgError('Regression system contains non-finite values.')

    chol, info = torch.linalg.cholesky_ex(a)  # pylint: disable=E1102
    if int(info.item()) == 0:
        inverse = torch.cholesky_inverse(chol)
        norm_a = a.abs().sum(dim=0).max()
        norm_inverse = inverse.abs().sum(dim=0).max()
        rcond = (norm_a * norm_inverse).reciprocal()
        del inverse
        if bool((torch.isfinite(rcond) & (rcond > cutoff)).item()):
            return chol, None

    return None, torch.linalg.pinv(a, rtol=cutoff, hermitian=True)  # pylint: disable=E1102


def demean_col(x_in: ArrayLike) -> ArrayLike:
    """Substract row mean from columns of numpy array."""
    return None if x_in is None else (x_in - np.mean(x_in, axis=0))


def standardize_col(x_in: ArrayLike, zero_tol: float = 1e-10) -> ArrayLike:
    """Standardize covariates."""
    if x_in is None:
        return None

    x_out = x_in - np.mean(x_in, axis=0)

    std_x = np.std(x_in, axis=0)
    valid = std_x > zero_tol
    if np.all(valid):
        return x_out / std_x

    if np.all(std_x < zero_tol):
        return x_out

    return x_out[:, valid] / std_x[valid]


def project_to_simplex(weight_in: NDArray[np.floating],
                       sum_out: float | np.floating,
                       dtype: DTypeLike = np.float64,
                       ) -> NDArray[np.floating]:
    """
    Euclidean projection of weight_in onto the simplex {a >= 0, sum(a) = sum_out}.
    
    O(n log n) via sorting (Duchi et al., 2008).
    """
    weight_in = np.asarray(weight_in, dtype=dtype)
    if sum_out <= 0:  # Do not do anything
        return weight_in

    u = np.sort(weight_in)[::-1]
    cssv = np.cumsum(u) - sum_out
    rho = np.nonzero(u - cssv / (np.arange(weight_in.size) + 1) > 0)[0]
    if rho.size == 0:
        # all entries project to zero except we must hit the sum z; fall back
        theta = (u.sum() - sum_out) / weight_in.size
    else:
        rho = rho[-1]
        theta = cssv[rho] / (rho + 1.0)
    weight_out = weight_in - theta
    weight_out[weight_out < 0.0] = 0.0

    return weight_out


def ridge_equivalent_weights_for_mean(x: NDArray[Any],
                                      w: NDArray[np.floating],
                                      lam: float, *,
                                      y: NDArray[np.floating] | None = None,
                                      x_eval: ArrayLike | list[NDArray[Any]] = None,
                                      int_dtype: DTypeLike = np.float64,
                                      out_dtype: DTypeLike = np.float64,
                                      weights_eval: ArrayLike = None,
                                      not_penalize_first_k: int = 1,
                                      return_residuals: bool = True,
                                      ) -> tuple[NDArray[Any] | list[NDArray[Any]],
                                                 ArrayLike | list[ArrayLike]]:
    """Compute ridge equivalent weights and optional outcome-specific residuals.

    Return (weights, residuals), or two lists when x_eval is a list.
    Weights have shape (n, 1). Residuals have shape (n,) for one outcome and
    (n, n_outcomes) for multiple outcomes. If x_eval is None, evaluate on x.
    """
    proj = RidgeProjector(x, w, lam=lam, dtype=int_dtype,
                          not_penalize_first_k=not_penalize_first_k,
                          )
    if x_eval is None:
        x_eval = np.asarray(x, dtype=int_dtype)

    if isinstance(x_eval, list):
        if not x_eval:
            return [], []

        resid = (proj.residuals(y, int_dtype=int_dtype, out_dtype=out_dtype)
                 if return_residuals and y is not None else None
                 )
        weight_list, resid_list = [], []
        for x_ev in x_eval:
            weight, _ = proj.weights_matrix_for_mean(x_ev,
                                                     y=None, avg_w=weights_eval,
                                                     int_dtype=int_dtype, out_dtype=out_dtype,
                                                     )
            weight_list.append(weight)
            resid_list.append(None if resid is None else resid.copy())

        return weight_list, resid_list

    return proj.weights_matrix_for_mean(x_eval,
                                        y=y if return_residuals else None,
                                        avg_w=weights_eval,
                                        int_dtype=int_dtype, out_dtype=out_dtype,
                                        )


class RidgeProjector:
    """
    Equivalent-weights projector for weighted Ridge.

    x must already include the intercept column.

    For any x_new, yhat = w_eq(x_new) @ y, where
    w_eq(x_new) = W X (X' W X + lam * P)^(-1) x_new,
    with P = diag([0,1,1,...]) by default (intercept unpenalized).
    """

    def __init__(self,
                 x: NDArray[Any],
                 w: NDArray[Any],
                 lam: float,
                 dtype: DTypeLike = np.float64, *,
                 not_penalize_first_k: int = 0,
                 ) -> None:
        x64 = np.ascontiguousarray(np.asarray(x, dtype=dtype))
        w64 = np.asarray(w, dtype=dtype)
        self.x = x64
        self.w = w64
        self.lam = float(lam)
        self.not_penalize_first_k = int(not_penalize_first_k)

        # gram + ridge
        wx = x64 * w64.reshape(-1, 1)
        g = x64.T @ wx                  # (p, p)

        p = x64.shape[1]

        pen_diag = np.ones(p, dtype=dtype)
        if self.not_penalize_first_k > 0:
            pen_diag[:not_penalize_first_k] = 0.0

        a = g + self.lam * np.diag(pen_diag)

        self._l, self._a_pinv = _regression_factor(a)
        self._use_chol = self._l is not None

    def _solve_a(self,
                 b: NDArray[np.floating],
                 dtype: DTypeLike = np.float64,
                 ) -> NDArray[np.floating]:
        b = np.asarray(b, dtype=dtype)
        if self._use_chol:
            return cho_solve((self._l, True), b)

        return self._a_pinv @ b

    def weights_matrix_for_mean(self,
                                x_new: NDArray[Any], *,
                                y: NDArray[Any] | None = None,
                                avg_w: ArrayLike | None = None,
                                int_dtype: DTypeLike = np.float64,
                                out_dtype: DTypeLike = np.float64,
                                ) -> tuple[NDArray[Any], NDArray[Any] | None]:
        """Compute equivalent weights and optional outcome-specific residuals.

        Weights have shape (n, 1). Residuals have shape (n,) for a vector or
        single-column outcome, and (n, n_outcomes) for multiple outcomes.
        """
        xn = np.asarray(x_new, dtype=int_dtype)
        if xn.ndim == 1:
            xbar = xn
        else:
            if avg_w is None:
                xbar = xn.mean(axis=0)
            else:
                a = np.asarray(avg_w, dtype=int_dtype)
                a = a / a.sum()
                xbar = a @ xn

        u = self._solve_a(xbar, dtype=int_dtype)   # (p,)
        z = self.x @ u                              # (n,)

        # return (self.w * z.reshape(-1, 1)).astype(out_dtype, copy=False)
        w_eq = (self.w * z.reshape(-1, 1)).astype(out_dtype, copy=False)

        if y is None:
            return w_eq, None

        resid = self.residuals(y, int_dtype=int_dtype, out_dtype=out_dtype)

        return w_eq, resid

    def residuals(self,
                  y: NDArray[Any], *,
                  int_dtype: DTypeLike = np.float64,
                  out_dtype: DTypeLike = np.float64,
                  ) -> NDArray[Any]:
        """Compute outcome-specific residuals using the existing ridge system.

        A vector or single-column outcome retains the legacy (n,) return shape.
        Multiple outcomes return (n, n_outcomes), with the same penalty for all.
        """
        y_arr = np.asarray(y, dtype=int_dtype)
        if y_arr.ndim not in (1, 2) or y_arr.shape[0] != self.x.shape[0]:
            raise ValueError('y must be a vector or matrix with one row per training observation.')
        if y_arr.ndim == 2 and y_arr.shape[1] == 0:
            raise ValueError('y must contain at least one outcome.')

        if y_arr.ndim == 1 or y_arr.shape[1] == 1:
            y_arr = y_arr.reshape(-1)
            rhs = self.x.T @ (self.w.reshape(-1) * y_arr)
        else:
            rhs = self.x.T @ (self.w.reshape(-1, 1) * y_arr)

        beta = self._solve_a(rhs, dtype=int_dtype)

        return (y_arr - self.x @ beta).astype(out_dtype, copy=False)


# The following procedures are only needed for finding MSE-minimizing penalty
# terms efficiently.
def _ridge_solve_beta(g: NDArray[np.floating],
                      r: NDArray[np.floating],
                      lam: float,
                      pen_diag: NDArray[np.floating], *,
                      block_indices: tuple[NDArray[np.integer], ...] | None = None,
                      ) -> NDArray[np.floating]:
    """Solve the requested ridge system with the same conditioning check as final fitting."""
    a = g + lam * np.diag(pen_diag)
    chol, a_pinv = (_regression_factor(a) if block_indices is None
                   else _regression_factor_blocks(a, block_indices))
    if chol is not None:
        # CV uses one right-hand side; call the same LAPACK solver without batch dispatch.
        if (not isinstance(r, np.ndarray) or r.ndim != 1 or r.size == 0
                or r.shape[0] != chol.shape[0]):
            return cho_solve((chol, True), r)
        rhs = np.asarray_chkfinite(r)
        chol = np.asarray_chkfinite(chol)
        potrs, = get_lapack_funcs(('potrs',), (chol, rhs))
        beta, info = potrs(chol, rhs, lower=True, overwrite_b=False)
        if info != 0:
            raise ValueError(f'illegal value in {-info}th argument of internal potrs')
        return beta

    return a_pinv @ r


def _regression_gram_blocks(x: NDArray[np.floating],
                            wx: NDArray[np.floating],
                            w: NDArray[np.floating],
                            block_indices: tuple[NDArray[np.integer], ...],
                            ) -> NDArray[np.floating]:
    """Construct independent Gram blocks only after verifying disjoint row supports."""
    if (not np.all(np.isfinite(x)) or not np.all(np.isfinite(w))
            or not np.all(np.isfinite(wx))):
        return x.T @ wx

    used = np.zeros(x.shape[0], dtype=bool)
    rows = []
    for block in block_indices:
        active = np.any(x[:, block] != 0, axis=1)
        if np.any(used & active):
            return x.T @ wx
        used |= active
        rows.append(np.flatnonzero(active))

    gram = np.zeros((x.shape[1], x.shape[1]), dtype=np.result_type(x, wx))
    for block, row_indices in zip(block_indices, rows):
        selector = np.ix_(row_indices, block)
        gram[np.ix_(block, block)] = x[selector].T @ wx[selector]
    return gram


def ridge_cv_penalty(x: ArrayLike,
                     y: ArrayLike,
                     w: ArrayLike, *,
                     lambdas: ArrayLike | None = None,
                     k: int = 5,
                     shuffle: bool = True,
                     seed: int = 42,
                     not_penalize_first_k: int = 0,
                     dtype: DTypeLike = np.float64,
                     block_indices: tuple[NDArray[np.integer], ...] | None = None,
                     normalize_train_weights: bool = False,
                     ) -> tuple[float, dict[str, Any]]:
    """
    Choose ridge penalty by k-fold CV minimizing weighted MSE on validation folds.

    Returns (best_lambda, info) where info has:
      - 'lambdas': tested lambdas
      - 'wmse': mean weighted MSE per lambda (shape (L,))
      - 'wmse_per_fold': (L, k)

    Optional blocks must partition the columns, with indices increasing within each block.
    Each fold uses block factorization only when its Gram matrix has exact zero cross-block entries.
    normalize_train_weights uses a unit-sum fitting loss in each fold; validation
    weights are unchanged. The default preserves existing callers' penalty scales.
    """
    x = np.ascontiguousarray(np.asarray(x, dtype=dtype))
    y = np.asarray(y, dtype=dtype).reshape(-1)
    w = np.asarray(w, dtype=dtype).reshape(-1)
    n, p = x.shape

    off_block = None
    if block_indices is not None:
        blocks = []
        for block in block_indices:
            indices = np.asarray(block)
            if (indices.ndim != 1 or indices.size == 0
                    or not np.issubdtype(indices.dtype, np.integer)
                    or indices[0] < 0 or indices[-1] >= p
                    or np.any(indices[1:] <= indices[:-1])):
                raise ValueError('Regression blocks need increasing integer column indices.')
            blocks.append(indices.astype(np.intp, copy=False))
        if not blocks or not np.array_equal(np.sort(np.concatenate(blocks)), np.arange(p)):
            raise ValueError('Regression blocks must cover every column exactly once.')
        block_indices = tuple(blocks)
        off_block = np.ones((p, p), dtype=bool)
        for block in block_indices:
            off_block[np.ix_(block, block)] = False

    if lambdas is None:
        lambdas = np.logspace(-6, 3, 20, dtype=float)
    lambdas = np.asarray(lambdas, dtype=float)

    # penalty diag (assume first column is intercept)
    pen_diag = np.ones(p, dtype=dtype)
    if not_penalize_first_k > 0:
        pen_diag[:not_penalize_first_k] = 0.0

    # build folds
    idx = np.arange(n)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(idx)
    folds = np.array_split(idx, k)

    # Only a constant column unpenalized in the original design is an intercept.
    # A block of version dummies does not necessarily contain such a column.
    intercept_idx = None
    if n > 0 and not_penalize_first_k > 0:
        unpenalized = x[:, :not_penalize_first_k]
        first = unpenalized[0]
        constant = (np.isfinite(first) & (first != 0.0)
                    & np.all(unpenalized == first, axis=0))
        candidates = np.flatnonzero(constant)
        if candidates.size:
            intercept_idx = int(candidates[0])

    ls = lambdas.size
    wmse = np.zeros(ls, dtype=float)
    wmse_per_fold = np.empty((ls, k), dtype=float)
    w_sum = 0.0

    # Evaluate all penalties for one fold before constructing the next fold's Gram matrix.
    for i in range(k):
        val_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])

        xt = x[train_idx]
        yt = y[train_idx]
        wt = w[train_idx]
        if normalize_train_weights:
            total_weight = float(wt.sum())
            if not np.isfinite(total_weight) or total_weight <= 0.0 or np.any(wt < 0.0):
                raise ValueError('Ridge calibration needs nonnegative weights with positive mass.')
            wt /= total_weight
        x_val = x[val_idx]
        y_center = 0.0
        if intercept_idx is not None:
            total = float(wt.sum())
            if total > 0.0:
                # Protect the intercept even if a CV fold has constant/collinear X.
                center = (wt @ xt) / total
                center[intercept_idx] = 0.0
                xt -= center
                x_val -= center
                y_center = float(wt @ yt) / total
                yt -= y_center

        wx = xt * wt.reshape(-1, 1)
        g = (xt.T @ wx if block_indices is None
             else _regression_gram_blocks(xt, wx, wt, block_indices))
        r = xt.T @ (wt * yt)

        fold_blocks = block_indices
        if fold_blocks is not None and np.any(g[off_block] != 0):
            fold_blocks = None

        y_val = y[val_idx]
        w_val = w[val_idx]
        wv = float(np.sum(w_val))
        w_sum += wv

        for li, lam in enumerate(lambdas):
            beta = _ridge_solve_beta(g, r, lam, pen_diag, block_indices=fold_blocks)
            y_hat = x_val @ beta + y_center
            resid = y_val - y_hat
            se = float(np.sum(w_val * resid * resid))
            wmse_per_fold[li, i] = se / max(wv, 1e-300)
            wmse[li] += se

        # Release this fold before allocating the next fold's training arrays and Gram matrix.
        del xt, yt, wt, wx, g, r, x_val, y_val, w_val

    wmse /= max(w_sum, 1e-300)
    # pick the lambda with smallest mean WMSE (tie → smallest lambda)
    best_idx = int(np.argmin(wmse))
    best_lambda = float(lambdas[best_idx])

    info = {'lambdas': lambdas,
            'wmse': wmse,
            'wmse_per_fold': wmse_per_fold,
            'best_idx': best_idx,
            }
    return best_lambda, info


def wls_equivalent_weights_for_mean(x: NDArray[Any],
                                    w: NDArray[np.floating], *,
                                    x_eval: ArrayLike | list[NDArray[Any]] = None,
                                    y: NDArray[Any] | None = None,
                                    int_dtype: DTypeLike = np.float64,
                                    out_dtype: DTypeLike = np.float64,
                                    weights_eval: ArrayLike = None,
                                    return_residuals: bool = True,
                                    ) -> tuple[NDArray[Any] | list[NDArray[Any]],
                                               ArrayLike | list[ArrayLike]]:
    """Compute WLS equivalent weights and optional outcome-specific residuals.

    Return (weights, residuals), or two lists when x_eval is a list.
    Weights have shape (n, 1). Residuals have shape (n,) for one outcome and
    (n, n_outcomes) for multiple outcomes. If x_eval is None, evaluate on x.
    """
    proj = WLSProjector(x, w, dtype=int_dtype)
    if x_eval is None:
        x_eval = np.asarray(x, dtype=int_dtype)

    if isinstance(x_eval, list):
        if not x_eval:
            return [], []

        resid = (proj.residuals(y, int_dtype=int_dtype, out_dtype=out_dtype)
                 if return_residuals and y is not None else None
                 )
        weight_list, resid_list = [], []
        for x_ev in x_eval:
            weight, _ = proj.weights_matrix_for_mean(x_ev,
                                                     y=None, avg_w=weights_eval,
                                                     int_dtype=int_dtype, out_dtype=out_dtype,
                                                     )
            weight_list.append(weight)
            resid_list.append(None if resid is None else resid.copy())

        return weight_list, resid_list

    return proj.weights_matrix_for_mean(x_eval,
                                        y=y if return_residuals else None,
                                        avg_w=weights_eval,
                                        int_dtype=int_dtype, out_dtype=out_dtype,
                                        )


class WLSProjector:
    """Equivalent-weights projector for WLS with sampling weights.
    
    x must already include the intercept column.

    For any x_new, yhat = w_eq(x_new) @ y, where
    w_eq(x_new) = W X (X' W X)^{-1} x_new.
    """

    def __init__(self,
                 x: NDArray[Any],
                 w: NDArray[Any],
                 dtype: DTypeLike = np.float64,
                 ) -> None:
        # accept float32 input, work in float64 internally
        x64 = np.ascontiguousarray(np.asarray(x, dtype=dtype))
        w64 = np.asarray(w, dtype=dtype)
        self.x = x64
        self.w = w64

        wx = x64 * w64.reshape(-1, 1)
        g = x64.T @ wx  # (p, p)
        self._l, self._g_pinv = _regression_factor(g)
        self._use_chol = self._l is not None

    def _solve_g(self,
                 b: NDArray[np.floating],
                 dtype: DTypeLike = np.float64,
                 ) -> NDArray[np.floating]:
        b = np.asarray(b, dtype=dtype)
        if self._use_chol:
            return cho_solve((self._l, True), b)

        return self._g_pinv @ b


    def weights_matrix_for_mean(self,
                                x_new: NDArray[Any], *,
                                y: NDArray[Any] | None = None,
                                avg_w: ArrayLike = None,
                                int_dtype: DTypeLike = np.float64,
                                out_dtype: DTypeLike = np.float64,
                                ) -> tuple[NDArray[Any], NDArray[Any] | None]:
        """Compute equivalent weights and optional outcome-specific residuals.

        Weights have shape (n, 1). Residuals have shape (n,) for a vector or
        single-column outcome, and (n, n_outcomes) for multiple outcomes.
        If avg_w is given, use a weighted average over the rows of x_new.
        """
        xn = np.asarray(x_new, dtype=int_dtype)
        if xn.ndim == 1:
            xbar = xn
        else:
            if avg_w is None:
                xbar = xn.mean(axis=0)
            else:
                a = np.asarray(avg_w, dtype=int_dtype)
                a = a / a.sum()                      # normalize
                xbar = a @ xn                        # weighted mean row
        # u = self._solve_g(xbar, dtype=int_dtype)     # (p,)
        # z = self.x @ u                              # (n,)
        # return (self.w * z.reshape(-1, 1)).astype(out_dtype, copy=False)
        u = self._solve_g(xbar, dtype=int_dtype)     # (p,)
        z = self.x @ u                              # (n,)

        w_eq = (self.w * z.reshape(-1, 1)).astype(out_dtype, copy=False)
        if y is None:
            return w_eq, None

        resid = self.residuals(y, int_dtype=int_dtype, out_dtype=out_dtype)

        return w_eq, resid

    def residuals(self,
                  y: NDArray[Any], *,
                  int_dtype: DTypeLike = np.float64,
                  out_dtype: DTypeLike = np.float64,
                  ) -> NDArray[Any]:
        """Compute outcome-specific residuals using the existing WLS system.

        A vector or single-column outcome retains the legacy (n,) return shape.
        Multiple outcomes return (n, n_outcomes).
        """
        y_arr = np.asarray(y, dtype=int_dtype)
        if y_arr.ndim not in (1, 2) or y_arr.shape[0] != self.x.shape[0]:
            raise ValueError('y must be a vector or matrix with one row per training observation.')
        if y_arr.ndim == 2 and y_arr.shape[1] == 0:
            raise ValueError('y must contain at least one outcome.')

        if y_arr.ndim == 1 or y_arr.shape[1] == 1:
            y_arr = y_arr.reshape(-1)
            rhs = self.x.T @ (self.w.reshape(-1) * y_arr)
        else:
            rhs = self.x.T @ (self.w.reshape(-1, 1) * y_arr)

        beta = self._solve_g(rhs, dtype=int_dtype)

        return (y_arr - self.x @ beta).astype(out_dtype, copy=False)


    def weights_for(self,
                    x_new: NDArray[Any],
                    int_dtype: DTypeLike = np.float64,
                    out_dtype: DTypeLike = np.float64,
                    ) -> NDArray[np.floating]:
        """Compute weights. CURRENTLY NOT USED."""
        x_new = np.asarray(x_new, dtype=int_dtype)       # (p,)
        u = self._solve_g(x_new, dtype=int_dtype)        # (p,)
        z = self.x @ u                                  # (n,)

        return (self.w * z).astype(out_dtype, copy=False)


    def predict(self,
                y: NDArray[Any],
                x_new: NDArray[Any],
                int_dtype: DTypeLike = np.float64,
                out_dtype: DTypeLike = np.float64,
                ) -> NDArray[np.floating]:
        """Predict the outcome as weighted mean. CURRENTLY NOT USED."""
        y = np.asarray(y, dtype=int_dtype)
        xn = np.asarray(x_new, dtype=int_dtype)
        if xn.ndim == 1:
            w_eq = self.weights_for(xn,
                                    int_dtype=int_dtype,
                                    out_dtype=int_dtype,
                                    )
            return np.array(w_eq @ y, dtype=out_dtype)
        # batch
        u = self._solve_g(xn.T, dtype=int_dtype)         # (p, m)
        z = self.x @ u                                   # (n, m)
        wz = z * self.w.reshape(-1, 1)                   # (n, m)

        return (wz.T @ y).astype(out_dtype, copy=False)  # (m,)

    def predict_mean(self,
                     y: NDArray[Any],
                     x_new: NDArray[Any], *,
                     avg_w: ArrayLike = None,
                     int_dtype: DTypeLike = np.float64,
                     out_dtype: DTypeLike = np.float64,
                     ) -> NDArray[Any]:
        """Scalar average prediction over x_new (or weighted average with avg_w).
        
        CURRENTLY NOT USED.
        """
        y64 = np.asarray(y, dtype=int_dtype)
        w_eq_mean = self.weights_matrix_for_mean(x_new,
                                                 avg_w=avg_w,
                                                 int_dtype=int_dtype,
                                                 out_dtype=int_dtype,
                                                 )
        return np.array(w_eq_mean @ y64, dtype=out_dtype)

    def weights_matrix(self,
                       x_new: NDArray[Any],
                       int_dtype: DTypeLike = np.float64,
                       out_dtype: DTypeLike = np.float64,
                       ) -> NDArray[np.floating]:
        """Compute new weights to compute average prediction. CURRENTLY NOT USED."""
        xn = np.asarray(x_new, dtype=int_dtype)
        if xn.ndim == 1:
            xn = xn.reshape(1, -1)
        u = self._solve_g(xn.T, dtype=int_dtype)        # (p, m)
        z = self.x @ u                                  # (n, m)

        return (z * self.w.reshape(-1, 1)).T.astype(out_dtype, copy=False)

    def projector_matrix(self,
                         int_dtype: DTypeLike = np.float64,
                         out_dtype: DTypeLike = np.float64,
                         ) -> NDArray[np.floating]:
        """Return s = W X (X' W X)^{-1}  so that w_eq(x_new) = s @ x_new.

        Useful when you’ll form many equivalent-weight vectors.
        CURRENTLY NOT USED.
        """
        p = self.x.shape[1]
        inv_g = self._solve_g(np.eye(p, dtype=int_dtype))    # (p, p) via solves
        s = (self.x * self.w.reshape(-1, 1)) @ inv_g         # (n, p)

        return s.astype(out_dtype, copy=False)


def wls_equivalent_weights(x: NDArray[Any],
                           w: NDArray[np.floating],
                           x_new: ArrayLike = None,
                           int_dtype: DTypeLike = np.float64,
                           out_dtype: DTypeLike = np.float64,
                           ) -> NDArray[np.floating]:
    """Compute new weights. CURRENTLY NOT USED."""
    proj = WLSProjector(x, w, dtype=int_dtype)
    if x_new is None:
        x_new = np.asarray(x, dtype=int_dtype)

    return proj.weights_matrix(x_new, out_dtype=out_dtype)


def wls_predict_fast(x: NDArray[Any],
                     w: NDArray[np.floating],
                     y: NDArray[Any], *,
                     x_new: NDArray[Any] | None = None,
                     int_dtype: DTypeLike = np.float64,
                     out_dtype: DTypeLike = np.float64,
                     ) -> NDArray[Any]:
    """Do fast predictions. CURRENTLY NOT USED."""
    # avoids materializing the (m x n) weights matrix — faster/leaner for big n
    proj = WLSProjector(x, w, dtype=int_dtype)
    if x_new is None:
        x_new = np.asarray(x, dtype=int_dtype)

    return proj.predict(y, x_new, out_dtype=out_dtype)


def wls_weights_and_pred(x: NDArray[Any],
                         w: NDArray[np.floating],
                         y: NDArray[Any], *,
                         x_new: ArrayLike = None,
                         int_dtype: DTypeLike = np.float64,
                         out_dtype: DTypeLike = np.float64,
                         ) -> tuple[NDArray[np.floating], NDArray[Any]]:
    """Compute predictions and update weights. CURRENTLY NOT USED."""
    proj = WLSProjector(x, w, dtype=int_dtype)
    if x_new is None:
        x_new = np.asarray(x, dtype=int_dtype)
    w_eq = proj.weights_matrix(x_new, out_dtype=out_dtype)     # shape (m, n)
    yhat = (w_eq @ np.asarray(y, dtype=int_dtype)).astype(out_dtype, copy=False)

    return w_eq, yhat


# Below are corresponding functions using Tensors and GPU (cuda)
def _ridge_solve_beta_cuda(g: torch.Tensor,
                           r: torch.Tensor,
                           lam: torch.Tensor,
                           pen_diag: torch.Tensor,
                           ) -> torch.Tensor:
    """Solve the requested ridge system using the final-fitting conditioning policy."""
    require_torch()
    a = g.clone()
    a.diagonal().add_(lam * pen_diag)
    chol, a_pinv = _regression_factor_cuda(a)
    if chol is not None:
        return torch.cholesky_solve(r.unsqueeze(1), chol).squeeze(1)

    return a_pinv @ r


def _make_k_folds_cuda(n: int,
                       k: int,
                       *,
                       device: torch.device,
                       shuffle: bool,
                       seed: int,
                       ) -> list[torch.Tensor]:
    """Return list of k index tensors (on device), similar to np.array_split."""
    require_torch()
    if k <= 1:
        raise ValueError('k must be at least 2')
    if n <= 0:
        raise ValueError('n must be positive')

    k = min(k, n)

    idx = torch.arange(n, device=device)
    if shuffle:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        idx = idx[torch.randperm(n, generator=gen, device=device)]

    base = n // k
    rem = n % k
    folds: list[torch.Tensor] = []
    start = 0
    for i in range(k):
        size = base + (1 if i < rem else 0)
        folds.append(idx[start:start + size])
        start += size
    return folds


def ridge_cv_penalty_cuda(x: torch.Tensor,
                          y: torch.Tensor,
                          w: torch.Tensor, *,
                          lambdas: TensorLike = None,
                          k: int = 5,
                          shuffle: bool = True,
                          seed: int = 42,
                          not_penalize_first_k: int = 0,
                          dtype: TorchDType | None = None,
                          ) -> tuple[float, dict[str, Any]]:
    """
    Choose ridge penalty by k-fold CV minimizing weighted MSE on validation folds.

    Returns (best_lambda, info) where info has:
      - 'lambdas': tested lambdas (CPU tensor)
      - 'wmse': mean weighted MSE per lambda (CPU tensor, shape (L,))
      - 'wmse_per_fold': (CPU tensor, shape (L, k))
      - 'best_idx': int
    """
    require_torch()  # Deals with default values to make it save for failed torch import
    if dtype is None:
        dtype = torch.float64

    if x.ndim != 2:
        raise TypeError('x must be 2D')
    n, p = x.shape

    device = x.device

    # Ensure dtype/shape consistency (assume already on GPU; this is cast-only)
    x = x.to(dtype=dtype).contiguous()
    y = y.to(dtype=dtype).reshape(-1)
    w = w.to(dtype=dtype).reshape(-1)

    if y.numel() != n or w.numel() != n:
        raise ValueError('y and w must have length n = x.shape[0]')

    if lambdas is None:
        lambdas = torch.logspace(-6, 3, steps=20, base=10.0, device=device, dtype=dtype)
    else:
        lambdas = lambdas.to(device=device, dtype=dtype).reshape(-1)

    # penalty diagonal (first columns optionally unpenalized)
    pen_diag = torch.ones(p, device=device, dtype=dtype)
    if not_penalize_first_k > 0:
        pen_diag[:not_penalize_first_k] = 0.0

    # build folds on GPU
    folds = _make_k_folds_cuda(n, k, device=device, shuffle=shuffle, seed=seed)
    k_eff = len(folds)

    # Preserve an explicit unpenalized constant; version dummies alone are not one.
    intercept_idx = None
    if n > 0 and not_penalize_first_k > 0:
        unpenalized = x[:, :not_penalize_first_k]
        first = unpenalized[0]
        constant = (torch.isfinite(first) & (first != 0.0)
                    & torch.all(unpenalized == first, dim=0))
        candidates = torch.nonzero(constant, as_tuple=False).reshape(-1)
        if candidates.numel():
            intercept_idx = int(candidates[0].item())

    ls = int(lambdas.numel())
    se_sum = torch.zeros(ls, device=device, dtype=dtype)
    w_sum = torch.zeros((), device=device, dtype=dtype)
    wmse_per_fold = torch.empty((ls, k_eff), device=device, dtype=torch.float64)
    eps = torch.tensor(1e-300, device=device, dtype=dtype)

    # Evaluate all penalties for one fold before constructing the next fold's Gram matrix.
    all_idx = torch.arange(n, device=device)
    for i in range(k_eff):
        val_idx = folds[i]
        mask = torch.ones(n, device=device, dtype=torch.bool)
        mask[val_idx] = False
        train_idx = all_idx[mask]

        xt = x[train_idx]
        yt = y[train_idx]
        wt = w[train_idx]
        x_val = x[val_idx]
        y_center = torch.zeros((), device=device, dtype=dtype)
        if intercept_idx is not None:
            total = wt.sum()
            if bool((total > 0.0).item()):
                center = (wt @ xt) / total
                center[intercept_idx] = 0.0
                xt.sub_(center)
                x_val.sub_(center)
                y_center = (wt @ yt) / total
                yt.sub_(y_center)

        wx = xt * wt.unsqueeze(1)
        g = xt.transpose(0, 1) @ wx
        r = xt.transpose(0, 1) @ (wt * yt)

        y_val = y[val_idx]
        w_val = w[val_idx]
        wv = w_val.sum()
        w_sum = w_sum + wv

        for li in range(ls):
            beta = _ridge_solve_beta_cuda(g, r, lambdas[li], pen_diag)
            y_hat = x_val @ beta + y_center
            resid = y_val - y_hat
            se = (w_val * resid.square()).sum()
            wmse_per_fold[li, i] = (se / torch.maximum(wv, eps)).to(dtype=torch.float64)
            se_sum[li] = se_sum[li] + se

        # Release this fold before allocating the next fold's large arrays.
        del xt, yt, wt, wx, g, r, x_val, y_val, w_val

    wmse = (se_sum / torch.maximum(w_sum, eps)).to(dtype=torch.float64)

    # pick smallest wmse (tie-breaking: argmin returns first occurrence => smallest lambda)
    best_idx = int(torch.argmin(wmse).item())
    best_lambda = float(lambdas[best_idx].item())

    # Move diagnostics to CPU to avoid holding GPU memory
    info = {'lambdas': lambdas.detach().cpu(),
            'wmse': wmse.detach().cpu(),
            'wmse_per_fold': wmse_per_fold.detach().cpu(),
            'best_idx': best_idx,
            }
    return best_lambda, info


class RidgeProjectorCuda:
    """Projector for ridge-equivalent weights on GPU.

    Computes equivalent weights for linear ridge predictions:
        xbar' beta = sum_i (w_i * (x_i' u)) * y_i
    where u solves:
        (X' W X + lam * diag(pen_diag)) u = xbar
    """

    def __init__(self,
                 x: torch.Tensor,
                 w: torch.Tensor,
                 *,
                 lam: float | torch.Tensor,
                 dtype: TorchDType | None = None,
                 not_penalize_first_k: int = 1,
                 ) -> None:
        require_torch()
        if dtype is None:
            dtype = torch.float64

        if x.ndim != 2:
            raise ValueError('x must be 2D')
        n, p = x.shape

        if w.ndim == 2 and w.shape[1] == 1:
            w = w.reshape(-1)
        elif w.ndim != 1:
            raise TypeError('w must be 1D or (n, 1)')

        if w.numel() != n:
            raise ValueError('w must have length n = x.shape[0]')

        self.device = x.device
        self.dtype = dtype

        self.x = x.to(dtype=dtype).contiguous()
        w1 = w.to(device=self.device, dtype=dtype).contiguous()
        self.w = w1.reshape(-1, 1)  # (n, 1)

        lam_t = lam if torch.is_tensor(lam) else torch.tensor(lam, device=self.device, dtype=dtype)
        lam_t = lam_t.to(dtype=dtype)

        # penalty diagonal (0 for unpenalized, 1 otherwise)
        pen_diag = torch.ones(p, device=self.device, dtype=dtype)
        if not_penalize_first_k > 0:
            pen_diag[:not_penalize_first_k] = 0.0
        self.pen_diag = pen_diag

        # Gram matrix g = X' W X
        wx = self.x * w1.unsqueeze(1)               # (n, p)
        g = self.x.transpose(0, 1) @ wx             # (p, p)

        # A = g + lam * diag(pen_diag)
        a = g.clone()
        a.diagonal().add_(lam_t * pen_diag)

        self._chol, self._a_pinv = _regression_factor_cuda(a)
        self._use_chol = self._chol is not None

    def _solve_g_cuda(self, xbar: torch.Tensor) -> torch.Tensor:
        """Solve the ridge system for a vector or matrix of right-hand sides."""
        b = xbar.to(device=self.device, dtype=self.dtype)
        if b.ndim not in (1, 2) or b.shape[0] != self.x.shape[1]:
            raise ValueError('The right-hand side must have one row per regressor.')

        vector_rhs = b.ndim == 1
        if vector_rhs:
            b = b.reshape(-1, 1)

        u = torch.cholesky_solve(b, self._chol) if self._use_chol else self._a_pinv @ b

        return u.reshape(-1) if vector_rhs else u

    def weights_matrix_for_mean_cuda(self,
                                     x_new: torch.Tensor,
                                     y: torch.Tensor | None = None,
                                     *,
                                     avg_w: TensorLike = None,
                                     int_dtype: TorchDType | None = None,
                                     out_dtype: TorchDType | None = None,
                                     ) -> tuple[torch.Tensor, TensorLike]:
        """Compute equivalent weights and optional outcome-specific residuals.

        Weights have shape (n, 1). Residuals have shape (n,) for a vector or
        single-column outcome, and (n, n_outcomes) for multiple outcomes.
        If avg_w is given, use a weighted average over the rows of x_new.
        """
        require_torch()  # Deals with default values to make it save for failed torch import
        if int_dtype is None:
            int_dtype = torch.float64
        if out_dtype is None:
            out_dtype = torch.float64

        xn = x_new.to(device=self.device, dtype=int_dtype)

        if xn.ndim == 1:
            xbar = xn
        else:
            if avg_w is None:
                xbar = xn.mean(dim=0)
            else:
                a = avg_w.to(device=self.device, dtype=int_dtype).reshape(-1)
                s = a.sum()
                if not bool((s > 0).item()):
                    raise ValueError('avg_w must sum to a positive value')
                a = a / s
                xbar = a @ xn  # (p,)

        u = self._solve_g_cuda(xbar)          # (p,)
        z = self.x @ u                        # (n,)
        # (n, 1) and cast

        # return (self.w * z.reshape(-1, 1)).to(dtype=out_dtype)
        # (n, 1) and cast
        w_eq = (self.w * z.reshape(-1, 1)).to(dtype=out_dtype)

        if y is None:
            return w_eq, None

        resid = self.residuals_cuda(y, int_dtype=int_dtype, out_dtype=out_dtype)

        return w_eq, resid

    def residuals_cuda(self,
                       y: torch.Tensor, *,
                       int_dtype: TorchDType | None = None,
                       out_dtype: TorchDType | None = None,
                       ) -> torch.Tensor:
        """Compute outcome-specific residuals using the existing ridge system.

        A vector or single-column outcome retains the legacy (n,) return shape.
        Multiple outcomes return (n, n_outcomes), with the same penalty for all.
        """
        if int_dtype is None:
            int_dtype = torch.float64
        if out_dtype is None:
            out_dtype = torch.float64

        y_arr = y.to(device=self.device, dtype=int_dtype)
        if y_arr.ndim not in (1, 2) or y_arr.shape[0] != self.x.shape[0]:
            raise ValueError('y must be a vector or matrix with one row per training observation.')
        if y_arr.ndim == 2 and y_arr.shape[1] == 0:
            raise ValueError('y must contain at least one outcome.')

        if y_arr.ndim == 1 or y_arr.shape[1] == 1:
            y_arr = y_arr.reshape(-1)
            rhs = self.x.transpose(0, 1) @ (self.w.reshape(-1) * y_arr)
        else:
            rhs = self.x.transpose(0, 1) @ (self.w * y_arr)

        beta = self._solve_g_cuda(rhs)

        return (y_arr - self.x @ beta).to(dtype=out_dtype)


def ridge_equivalent_weights_for_mean_cuda(x: torch.Tensor,
                                           w: torch.Tensor,
                                           lam: float,
                                           y: torch.Tensor | None, *,
                                           x_eval: TensorLike | list[torch.Tensor] = None,
                                           int_dtype: TorchDType | None = None,
                                           out_dtype: TorchDType | None = None,
                                           weights_eval: TensorLike = None,
                                           not_penalize_first_k: int = 1,
                                           return_residuals: bool = True,
                                           ) -> tuple[torch.Tensor | list[torch.Tensor],
                                                      TensorLike | list[TensorLike]]:
    """Compute ridge equivalent weights and optional outcome-specific residuals.

    Return (weights, residuals), or two lists when x_eval is a list.
    Weights have shape (n, 1). Residuals have shape (n,) for one outcome and
    (n, n_outcomes) for multiple outcomes. If x_eval is None, evaluate on x.
    """
    require_torch()
    if int_dtype is None:
        int_dtype = torch.float64
    if out_dtype is None:
        out_dtype = torch.float64

    proj = RidgeProjectorCuda(x, w, lam=lam, dtype=int_dtype,
                              not_penalize_first_k=not_penalize_first_k,
                              )
    if x_eval is None:
        x_eval = x.to(dtype=int_dtype)

    if isinstance(x_eval, list):
        if not x_eval:
            return [], []

        resid = (proj.residuals_cuda(y, int_dtype=int_dtype, out_dtype=out_dtype)
                 if return_residuals and y is not None else None
                 )
        weight_list: list[torch.Tensor] = []
        resid_list: list[TensorLike] = []
        for x_ev in x_eval:
            weight, _ = proj.weights_matrix_for_mean_cuda(x_ev,
                                                          y=None, avg_w=weights_eval,
                                                          int_dtype=int_dtype,
                                                          out_dtype=out_dtype,
                                                          )
            weight_list.append(weight)
            resid_list.append(None if resid is None else resid.clone())

        return weight_list, resid_list

    return proj.weights_matrix_for_mean_cuda(x_eval,
                                             y=y if return_residuals else None,
                                             avg_w=weights_eval,
                                             int_dtype=int_dtype, out_dtype=out_dtype,
                                             )

def wls_equivalent_weights_for_mean_cuda(x: torch.Tensor,
                                         w: torch.Tensor, *,
                                         y: torch.Tensor | None = None,
                                         x_eval: TensorLike | list[torch.Tensor] = None,
                                         int_dtype: TorchDType | None = None,
                                         out_dtype: TorchDType | None = None,
                                         weights_eval: TensorLike = None,
                                         return_residuals: bool = True,
                                         ) -> tuple[torch.Tensor | list[torch.Tensor],
                                                    TensorLike | list[TensorLike]]:
    """Compute WLS equivalent weights and optional outcome-specific residuals.

    Return (weights, residuals), or two lists when x_eval is a list.
    Weights have shape (n, 1). Residuals have shape (n,) for one outcome and
    (n, n_outcomes) for multiple outcomes. If x_eval is None, evaluate on x.
    """
    require_torch()
    if int_dtype is None:
        int_dtype = torch.float64
    if out_dtype is None:
        out_dtype = torch.float64

    proj = WLSProjectorCuda(x, w, dtype=int_dtype)

    if x_eval is None:
        x_eval = x.to(dtype=int_dtype)

    if isinstance(x_eval, list):
        if not x_eval:
            return [], []

        resid = (proj.residuals_cuda(y, int_dtype=int_dtype, out_dtype=out_dtype)
                 if return_residuals and y is not None else None
                 )
        weight_list: list[torch.Tensor] = []
        resid_list: list[TensorLike] = []
        for x_ev in x_eval:
            weight, _ = proj.weights_matrix_for_mean_cuda(x_ev,
                                                          y=None, avg_w=weights_eval,
                                                          int_dtype=int_dtype,
                                                          out_dtype=out_dtype,
                                                          )
            weight_list.append(weight)
            resid_list.append(None if resid is None else resid.clone())

        return weight_list, resid_list

    return proj.weights_matrix_for_mean_cuda(x_eval,
                                             y=y if return_residuals else None,
                                             avg_w=weights_eval,
                                             int_dtype=int_dtype, out_dtype=out_dtype,
                                             )


class WLSProjectorCuda:
    """
    Equivalent-weights projector for WLS with sampling weights (GPU).

    x must already include the intercept column.

    For any x_new, yhat = w_eq(x_new)^T y, where
    w_eq(x_new) = W X (X' W X)^{-1} x_new.

    This class provides weights for the *mean* prediction over rows of x_new.
    """

    def __init__(self,
                 x: torch.Tensor,
                 w: torch.Tensor,
                 dtype: TorchDType | None = None,
                 ) -> None:
        require_torch()
        if dtype is None:
            dtype = torch.float64
        if x.ndim != 2:
            raise TypeError('x must be 2D')

        n = x.shape[0]

        if w.ndim == 2 and w.shape[1] == 1:
            w = w.reshape(-1)
        elif w.ndim != 1:
            raise TypeError('w must be 1D or (n, 1)')
        if w.numel() != n:
            raise ValueError('w must have length n = x.shape[0]')

        self.device = x.device
        self.dtype = dtype

        # Work in float64 by default
        self.x = x.to(device=self.device, dtype=dtype).contiguous()
        w1 = w.to(device=self.device, dtype=dtype).contiguous()
        self.w = w1.reshape(-1, 1)  # (n, 1)

        # Gram G = X' W X
        wx = self.x * w1.unsqueeze(1)                 # (n, p)
        g = self.x.transpose(0, 1) @ wx               # (p, p)

        self._chol, self._g_pinv = _regression_factor_cuda(g)
        self._use_chol = self._chol is not None

    def _solve_g_cuda(self, b: torch.Tensor) -> torch.Tensor:
        """Solve the WLS system for a vector or matrix of right-hand sides."""
        b = b.to(device=self.device, dtype=self.dtype)
        if b.ndim not in (1, 2) or b.shape[0] != self.x.shape[1]:
            raise ValueError('The right-hand side must have one row per regressor.')

        vector_rhs = b.ndim == 1
        if vector_rhs:
            b = b.reshape(-1, 1)

        u = torch.cholesky_solve(b, self._chol) if self._use_chol else self._g_pinv @ b

        return u.reshape(-1) if vector_rhs else u

    def weights_matrix_for_mean_cuda(self,
                                     x_new: torch.Tensor,
                                     y: torch.Tensor | None = None,
                                     *,
                                     avg_w: TensorLike = None,
                                     int_dtype: TorchDType | None = None,
                                     out_dtype: TorchDType | None = None,
                                     ) -> tuple[torch.Tensor, TensorLike]:
        """Compute equivalent weights and optional outcome-specific residuals.

        Weights have shape (n, 1). Residuals have shape (n,) for a vector or
        single-column outcome, and (n, n_outcomes) for multiple outcomes.
        If avg_w is given, use a weighted average over the rows of x_new.
        """
        require_torch()
        if int_dtype is None:
            int_dtype = torch.float64
        if out_dtype is None:
            out_dtype = torch.float64

        xn = x_new.to(device=self.device, dtype=int_dtype)

        # Compute xbar (p,)
        if xn.ndim == 1:
            xbar = xn
        else:
            if avg_w is None:
                xbar = xn.mean(dim=0)
            else:
                a = avg_w.to(device=self.device, dtype=int_dtype).reshape(-1)
                s = a.sum()
                if not bool((s > 0).item()):
                    raise ValueError('avg_w must sum to a positive value')
                a = a / s
                xbar = a @ xn

        u = self._solve_g_cuda(xbar)          # (p,)
        z = self.x @ u                        # (n,)

        # return (self.w * z.reshape(-1, 1)).to(dtype=out_dtype)
        w_eq = (self.w * z.reshape(-1, 1)).to(dtype=out_dtype)
        if y is None:
            return w_eq, None

        resid = self.residuals_cuda(y, int_dtype=int_dtype, out_dtype=out_dtype)

        return w_eq, resid

    def residuals_cuda(self,
                       y: torch.Tensor, *,
                       int_dtype: TorchDType | None = None,
                       out_dtype: TorchDType | None = None,
                       ) -> torch.Tensor:
        """Compute outcome-specific residuals using the existing WLS system.

        A vector or single-column outcome retains the legacy (n,) return shape.
        Multiple outcomes return (n, n_outcomes).
        """
        if int_dtype is None:
            int_dtype = torch.float64
        if out_dtype is None:
            out_dtype = torch.float64

        y_arr = y.to(device=self.device, dtype=int_dtype)
        if y_arr.ndim not in (1, 2) or y_arr.shape[0] != self.x.shape[0]:
            raise ValueError('y must be a vector or matrix with one row per training observation.')
        if y_arr.ndim == 2 and y_arr.shape[1] == 0:
            raise ValueError('y must contain at least one outcome.')

        if y_arr.ndim == 1 or y_arr.shape[1] == 1:
            y_arr = y_arr.reshape(-1)
            rhs = self.x.transpose(0, 1) @ (self.w.reshape(-1) * y_arr)
        else:
            rhs = self.x.transpose(0, 1) @ (self.w * y_arr)

        beta = self._solve_g_cuda(rhs)

        return (y_arr - self.x @ beta).to(dtype=out_dtype)


def safe_cholesky(a: torch.Tensor,
                  max_tries: int = 8,
                  jitter0: float | None = None
                  ) -> torch.Tensor:
    """Compute safe Cholesky decomposition."""
    # Ensure symmetry (important with GPU/float32 accumulation)
    a = 0.5 * (a + a.T)

    l, info = torch.linalg.cholesky_ex(a)        # pylint: disable=E1102
    if info.item() == 0:
        return l

    # Scale jitter to the matrix magnitude
    diag_mean = a.diagonal().abs().mean()
    if jitter0 is None:
        # Reasonable defaults: larger for float32, smaller for float64
        base = 1e-6 if a.dtype in (torch.float64, torch.complex128) else 1e-4
        jitter = base * (diag_mean.item() if diag_mean.isfinite() else 1.0)
    else:
        jitter = float(jitter0)

    i = torch.eye(a.shape[0], device=a.device, dtype=a.dtype)

    for _ in range(max_tries):
        l, info = torch.linalg.cholesky_ex(a + jitter * i)    # pylint: disable=E1102
        if info.item() == 0:
            return l
        jitter *= 10.0

    # If we get here, it’s genuinely problematic (or extremely ill-conditioned)
    raise torch.linalg.LinAlgError(f'Cholesky failed after {max_tries} jitter attempts; '
                                   'last jitter={jitter}'
                                   )
