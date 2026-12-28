"""Transfer cell labels between panels using counts and transcript depth.

Statistics
    Source folds hold out donors. A single target donor's shared-positive
    cells are split into five folds for penalty selection and cross-fitting.
    The model applies no hypothesis tests or confidence cutoff.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression


_AMBIGUOUS, _OUT_OF_REFERENCE = -2, -1  # source label codes
_NO_CALL, _OTHER = -1, -3  # output call codes
_C_GRID = (0.01, 0.1, 1.0, 10.0)
_MAX_INNER_FOLDS = 3
_MAX_TEACHER_ITER = 2000
_MISSING_CLASS_LOGIT = -30.0
_TEMPERATURES = np.exp(np.linspace(np.log(0.1), np.log(200.0), 100))

_LAMBDAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
_MAX_STUDENT_ITER = 2000
_N_FOLDS = 5
_TINY = 1e-300
_SEED = 20261202
_DENSE_IDENTITY_MAX_CLASSES = 45

# All intermediate sums of nonnegative counts are exact in float64 up to this bound.
_MAX_TOTAL = 2**53
_MAX_CLASSES = np.iinfo(np.int16).max + 1


@dataclass(frozen=True)
class Teacher:
    """Fitted shared-gene model, temperature and source metadata."""

    model: LogisticRegression
    temperature: float
    shared_genes: tuple[str, ...]
    class_names: tuple[str, ...]
    source_donors: tuple[str | int | float, ...]
    require_complete_reference: bool
    fit: dict[str, int | float]


def fit_teacher(counts, *, gene_names, shared_genes, labels, donors, class_names,
                require_complete_reference=False) -> Teacher:
    """Fit a teacher from labelled source cells using shared genes.

    Counts are dense or CSR with cells in rows and columns named by
    `gene_names`. Counts on selected genes must be nonnegative integers.
    Labels are indices into `class_names`, with -1 for outside the
    reference and -2 for ambiguous cells. Ambiguous and
    shared-empty cells are excluded from fitting. At least two source
    donors are required.

    Donor IDs are sorted and assigned round-robin to up to three folds.
    Each training complement must include all observed usable classes.
    In complete-reference mode it must include every named class, and
    outside labels are disallowed.
    """
    shared_genes = _names(shared_genes, "shared_genes")
    class_names = _names(class_names, "class_names")
    n_classes = len(class_names)
    if not 2 <= n_classes <= _MAX_CLASSES:
        raise ValueError(f"class_names must declare 2 to {_MAX_CLASSES} named classes")
    if not isinstance(require_complete_reference, (bool, np.bool_)):
        raise ValueError("require_complete_reference must be boolean")
    X = _selected_counts(counts, gene_names, shared_genes)
    donors = _donors(donors, X.shape[0])
    labels = _labels(labels, X.shape[0], n_classes, require_complete_reference)
    try:
        source_donors = tuple(sorted(set(donors)))
    except TypeError:
        raise ValueError("source donor IDs must have a common sort order") from None
    if len(source_donors) < 2:
        raise ValueError("at least two source donors are required for held-out fitting")
    use = _usable(labels, _row_total(X))
    y = np.where(labels == _OUT_OF_REFERENCE, n_classes, labels)
    observed = np.unique(y[use])
    if len(observed) < 2:
        raise ValueError("at least two shared-positive training classes are required")
    required = np.arange(n_classes) if require_complete_reference else observed

    # Include donors with no usable cells when assigning folds.
    n_folds = min(_MAX_INNER_FOLDS, len(source_donors))
    fold_of = {donor: i % _MAX_INNER_FOLDS for i, donor in enumerate(source_donors)}
    folds = np.array([fold_of[donor] for donor in donors])
    for held in range(n_folds):
        if not np.array_equal(np.unique(y[use & (folds != held)]), required):
            raise ValueError(f"source training complement {held} lacks a required shared-positive class")

    with _one_blas_thread():
        model, temperature, fit = _fit_source(_features(X), y, use, folds, n_classes + 1)
    return Teacher(model, temperature, shared_genes, class_names, source_donors,
                   bool(require_complete_reference), fit)


def call_target(teacher: Teacher, counts, *, gene_names, additional_genes, donors) -> dict:
    """Call cells from one unlabelled donor distinct from the source donors.

    The target panel must include the teacher's shared genes and a disjoint
    set of additional genes. A new student learns from teacher probabilities
    on shared-positive cells using count and transcript-depth features of
    the additional genes. At least five shared-positive cells are required
    for the five folds. Cells with only additional-gene counts use a student
    fitted on all shared-positive cells.

    Returns `teacher` and `student` dictionaries in input row order, plus
    student fit diagnostics in `fit`. Each arm has `call` (class index,
    -3 for outside, -1 for no counts in that arm), `probs` (named classes
    followed by outside), `scores` (top-class log odds, shape n by 1), and
    boolean `rejected` and `filtered` flags (both false). Outside calls
    have zero scores. No-count rows have zero scores and probabilities.
    """
    additional_genes = _names(additional_genes, "additional_genes")
    if set(teacher.shared_genes).intersection(additional_genes):
        raise ValueError("shared and additional genes must be disjoint")
    X = _selected_counts(counts, gene_names, teacher.shared_genes + additional_genes)
    target_donors = set(_donors(donors, X.shape[0]))
    if len(target_donors) != 1:
        raise ValueError("call_target requires exactly one target donor")
    if target_donors.intersection(teacher.source_donors):
        raise ValueError("source and target donor IDs overlap")

    n_shared = len(teacher.shared_genes)
    K = len(teacher.class_names)
    shared, additional = X[:, :n_shared], X[:, n_shared:]
    total_shared, total = _row_total(shared), _row_total(X)
    has_shared = total_shared > 0
    if has_shared.sum() < _N_FOLDS:
        raise ValueError("target requires at least five shared-positive cells for the five folds")

    with _one_blas_thread():
        teacher_logits = _logits(teacher.model, _features(shared), K + 1) / teacher.temperature
        log_p = _log_softmax(teacher_logits[has_shared])
        p = np.exp(log_p)
        log_pi = np.log(np.maximum(p.mean(axis=0), _TINY))
        log_teacher = np.broadcast_to(log_pi, teacher_logits.shape).copy()
        log_teacher[has_shared] = log_p

        fold = _target_folds(has_shared, _SEED)[has_shared]
        F = _features(additional).toarray()
        # Use a sparse identity at larger widths to avoid quadratic storage.
        identity = np.eye(K + 1) if K <= _DENSE_IDENTITY_MAX_CLASSES else sp.eye(K + 1, format="csr")
        has_new = not has_shared.all()
        cf = _cross_fit_student(
            F[has_shared], p, identity, log_pi, fold,
            F_new=F[~has_shared] if has_new else None,
        )
        log_q = np.empty_like(teacher_logits)
        log_q[has_shared] = cf["log_q"]
        if has_new:
            log_q[~has_shared] = cf["log_q_new"]
        student_logits = _fuse(log_teacher, log_q, log_pi, beta=1.0)
        fit = {key: cf[key] for key in ("lambda", "lambda_at_grid_edge", "n_iter", "converged", "at_iteration_limit")}
        fit["fold_counts"] = np.bincount(fold, minlength=_N_FOLDS).tolist()
        return {
            "teacher": _arm_arrays(teacher_logits, total_shared, K),
            "student": _arm_arrays(student_logits, total, K),
            "fit": fit,
        }


def _fit_source(F, labels, use, folds, n_cols):
    """Choose a teacher penalty and temperature using held-out donors."""
    oof = {c: np.full((len(labels), n_cols), np.nan) for c in _C_GRID}
    train_sizes = []
    for held in np.unique(folds):
        train, held_out = use & (folds != held), folds == held
        missing = sorted(set(np.unique(labels[use])) - set(np.unique(labels[train])))
        assert not missing, f"classes {missing} occur only in fold {held}"
        train_sizes.append(int(train.sum()))
        for c in _C_GRID:
            oof[c][held_out] = _logits(_fit_lr(F[train], labels[train], c), F[held_out], n_cols)
    best = min(_C_GRID, key=lambda c: _nll(oof[c][use], labels[use], _fit_temperature(oof[c][use], labels[use])))
    temperature = _fit_temperature(oof[best][use], labels[use])
    n_training_cells = int(use.sum())
    c_final = best * float(np.mean(train_sizes)) / n_training_cells
    fit = {
        "C": best,
        "C_scored_model": c_final,
        "temperature": temperature,
        "n_training_cells": n_training_cells,
        "n_folds": len(train_sizes),
    }
    return _fit_lr(F[use], labels[use], c_final), temperature, fit


def _fit_lr(F: sp.csr_matrix, y: np.ndarray, c: float) -> LogisticRegression:
    return LogisticRegression(C=c, max_iter=_MAX_TEACHER_ITER).fit(F, y)


def _logits(model: LogisticRegression, F: sp.csr_matrix, n_cols: int) -> np.ndarray:
    """Align logistic decision values to the class vocabulary."""
    decision = model.decision_function(F)
    if len(model.classes_) == 2:
        decision = np.column_stack([-decision / 2, decision / 2])
    z = np.full((F.shape[0], n_cols), _MISSING_CLASS_LOGIT)
    z[:, model.classes_] = decision
    return z


def _nll(logits: np.ndarray, y: np.ndarray, t: float = 1.0) -> float:
    z = logits / t
    return float(-(z[np.arange(len(y)), y] - logsumexp(z, axis=1)).mean())


def _fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    return float(_TEMPERATURES[int(np.argmin([_nll(logits, y, t) for t in _TEMPERATURES]))])


def _features(X: sp.csr_matrix) -> sp.csr_matrix:
    F = [_lognorm(X), sp.csr_matrix(np.log1p(np.asarray(X.sum(1))))]
    return sp.hstack(F).tocsr()


def _lognorm(X: sp.csr_matrix, scale: float = 100.0) -> sp.csr_matrix:
    """log1p of counts scaled to `scale` per cell, using the given genes only."""
    X = X.astype(np.float64).tocsr()
    tot = np.asarray(X.sum(1)).ravel()
    X = sp.diags(scale / np.maximum(tot, 1.0)) @ X
    X.data = np.log1p(X.data)
    return X.tocsr()


def _cross_fit_student(F, P: np.ndarray, A: np.ndarray, log_pi: np.ndarray, fold: np.ndarray, F_new=None,
                       lambdas=_LAMBDAS, max_iter: int = _MAX_STUDENT_ITER) -> dict:
    """Choose the penalty by held-out loss and return out-of-fold predictions.

    Rows in `F_new` use one fit of the selected penalty on all folded rows.
    """
    n, k = len(F), P.shape[1]
    folds = np.unique(fold)
    assert len(folds) >= 2 and all((fold == f).any() for f in folds), "every fold needs cells"
    oof = {lam: np.full((n, k), np.nan) for lam in lambdas}
    fits = {lam: [] for lam in lambdas}
    for f in folds:
        tr, te = fold != f, fold == f
        F_tr, P_tr, F_te = F[tr], P[tr], F[te]
        for lam in lambdas:
            fit = _fit_student(F_tr, P_tr, A, log_pi, lam, max_iter)
            oof[lam][te] = _student_log_proba(F_te, fit)
            fits[lam].append(fit)
    losses = {lam: _held_out_loss(oof[lam], P, A) for lam in lambdas}
    # Choose the smaller penalty when held-out losses tie.
    best = min(lambdas, key=lambda lam: (losses[lam], lam))
    used = list(fits[best])
    log_q_new = None
    if F_new is not None and len(F_new):
        full = _fit_student(F, P, A, log_pi, best, max_iter)
        used.append(full)
        log_q_new = _student_log_proba(F_new, full)
    return {
        "lambda": best,
        "log_q": oof[best],
        "log_q_new": log_q_new,
        "lambda_at_grid_edge": best in (lambdas[0], lambdas[-1]),
        "n_iter": max(f["n_iter"] for f in used),
        "at_iteration_limit": any(f["at_iteration_limit"] for f in used),
        "converged": all(f["converged"] for f in used),
    }


def _fit_student(F, P: np.ndarray, A: np.ndarray, log_pi: np.ndarray, lam: float, max_iter: int = _MAX_STUDENT_ITER) -> dict:
    """Fit by L-BFGS-B from zero weights and the log prior as intercept."""
    d, k = F.shape[1], P.shape[1]
    res = minimize(
        _student_loss_grad,
        np.concatenate([np.zeros(d * k), log_pi]),
        args=(F, P, A, lam),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iter},
    )
    return {
        "W": res.x[:d * k].reshape(d, k),
        "b": res.x[d * k:],
        "n_iter": int(res.nit),
        "at_iteration_limit": bool(res.nit >= max_iter),
        "converged": bool(res.status == 0),
    }


def _student_loss_grad(theta: np.ndarray, F: np.ndarray, P: np.ndarray, A: np.ndarray, lam: float) -> tuple[float, np.ndarray]:
    """Return soft-label loss and gradient with an L2 penalty on weights."""
    n, d = F.shape
    k = P.shape[1]
    W, b = theta[:d * k].reshape(d, k), theta[d * k:]
    q = np.exp(_log_softmax(F @ W + b))
    r = np.maximum(q @ A, _TINY)
    loss = -float((P * np.log(r)).sum()) / n + 0.5 * lam * float((W ** 2).sum())
    g = (P / r) @ A.T
    # Differentiate through the softmax.
    dz = -q * (g - (q * g).sum(1, keepdims=True)) / n
    return loss, np.concatenate([(F.T @ dz + lam * W).ravel(), dz.sum(0)])


def _student_log_proba(F, fit: dict) -> np.ndarray:
    return _log_softmax(F @ fit["W"] + fit["b"])


def _held_out_loss(log_q: np.ndarray, P: np.ndarray, A: np.ndarray) -> float:
    """The student's loss without the penalty, for predictions of cells the fit did not see."""
    return float(-(P * np.log(np.maximum(np.exp(log_q) @ A, _TINY))).sum(1).mean())


def _fuse(log_p_teacher: np.ndarray, log_q: np.ndarray, log_pi: np.ndarray, beta: float) -> np.ndarray:
    """z = log P_T + beta (log Q - log pi)."""
    return log_p_teacher + beta * (log_q - log_pi)


def _target_folds(has_S: np.ndarray, seed: int) -> np.ndarray:
    """Assign shared-positive rows to folds and mark the other rows -1."""
    idx = np.flatnonzero(has_S)
    fold = np.full(len(has_S), -1)
    fold[idx] = _make_folds(len(idx), _N_FOLDS, seed)
    return fold


def _make_folds(n: int, k: int, seed: int) -> np.ndarray:
    """Assign rows at random to folds of nearly equal size."""
    fold = np.empty(n, dtype=int)
    fold[np.random.default_rng([seed, 1]).permutation(n)] = np.arange(n) % k
    return fold


def _row_total(X) -> np.ndarray:
    return np.asarray(X.sum(1)).ravel()


def _usable(y: np.ndarray, total: np.ndarray) -> np.ndarray:
    """Select rows with a usable label and at least one shared-gene count."""
    return (y != _AMBIGUOUS) & (total > 0)


def _log_softmax(z: np.ndarray) -> np.ndarray:
    return z - logsumexp(z, axis=1, keepdims=True)


@contextmanager
def _one_blas_thread():
    """Run numerical kernels with one thread."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError as e:
        raise SystemExit(f"threadpoolctl is required to limit numerical library threads ({e})")
    with threadpool_limits(limits=1):
        yield


def _arm_arrays(z: np.ndarray, total: np.ndarray, K: int) -> dict:
    """Encode row-ordered calls, log-odds scores and probabilities."""
    z, total = np.asarray(z, dtype=np.float64), np.asarray(total)
    pred, score = _call_scores(z, total, K)
    top = z.argmax(1)
    call = np.where(total > 0, np.where(top == K, _OTHER, top), _NO_CALL).astype(np.int16)
    assert ((pred >= 0) == (call >= 0)).all(), "call_scores and the call codes disagree"
    probs = _softmax(z)
    probs[total <= 0, :] = 0.0
    n = len(z)
    return {
        "call": call,
        "rejected": np.zeros(n, bool),
        "filtered": np.zeros(n, bool),
        "scores": np.where(np.isfinite(score), score, 0.0)[:, None],
        "probs": probs,
    }


def _call_scores(z: np.ndarray, total: np.ndarray, reject_col: int) -> tuple[np.ndarray, np.ndarray]:
    """Return calls and log odds for nonempty rows with a named top class."""
    assert np.isfinite(z).all(), "non-finite logits"
    post = _softmax(z)
    top = post.argmax(1)
    called = (total > 0) & (top != reject_col)
    return np.where(called, top, -1), np.where(called, _log_odds(z), -np.inf)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def _log_odds(z: np.ndarray) -> np.ndarray:
    """Compute the log odds of the largest logit against all other logits."""
    top = z.argmax(1)
    rest = z.astype(np.float64).copy()
    rest[np.arange(len(z)), top] = -np.inf
    return z[np.arange(len(z)), top] - logsumexp(rest, axis=1)


def _names(values, name):
    if np.ma.is_masked(values):
        raise ValueError(f"{name} must contain no missing names")
    values = np.asarray(values, dtype=object)
    if values.ndim != 1 or not len(values) or any(not isinstance(v, str) or not v for v in values):
        raise ValueError(f"{name} must be a nonempty vector of nonempty strings")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must contain unique strings")
    return tuple(values)


def _row_vector(values, n_rows, name):
    if np.ma.is_masked(values):
        raise ValueError(f"{name} must contain no missing values")
    dtype = getattr(values, "dtype", None)
    # Object conversion can turn nanosecond temporal values into integers.
    if getattr(dtype, "kind", None) in ("M", "m"):
        raise ValueError(f"{name} must use a non-temporal dtype")
    values = np.asarray(values, dtype=object)
    if values.shape != (n_rows,):
        raise ValueError(f"{name} must be a row-aligned vector of length {n_rows}")
    return values


def _is_integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_, np.timedelta64))


def _donors(values, n_rows):
    donors = _row_vector(values, n_rows, "donors").copy()
    for i, donor in enumerate(donors):
        if _is_integer(donor):
            donors[i] = int(donor)
        elif not (isinstance(donor, str) and donor
                  or isinstance(donor, (float, np.floating)) and np.isfinite(donor)):
            raise ValueError("donors must contain nonempty string or finite numeric IDs")
    return donors


def _labels(values, n_rows, n_classes, complete):
    labels = _row_vector(values, n_rows, "labels")
    if any(not _is_integer(label) or not _AMBIGUOUS <= int(label) < n_classes for label in labels):
        raise ValueError("labels must be integer codes in the declared class vocabulary or -2/-1")
    labels = labels.astype(np.int64)
    if complete and (labels == _OUT_OF_REFERENCE).any():
        raise ValueError("complete-reference mode does not accept outside labels")
    return labels


def _scalar_count(value):
    if _is_integer(value) and 0 <= int(value) <= _MAX_TOTAL:
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = np.longdouble(value)
        if np.isfinite(value) and 0 <= value <= _MAX_TOTAL and value == np.trunc(value):
            return int(value)
    raise ValueError("selected counts must be finite nonnegative integers within the exact count range")


def _integer_counts(values):
    if np.ma.is_masked(values):
        raise ValueError("selected counts must be present")
    values = np.asarray(values)
    if values.dtype.kind == "O":
        return np.fromiter(map(_scalar_count, values.flat), dtype=np.int64, count=values.size).reshape(values.shape)
    kind = values.dtype.kind
    if kind == "f":
        values = values.astype(np.result_type(values.dtype, np.float64), copy=False)
        if not np.isfinite(values).all() or (values != np.trunc(values)).any():
            raise ValueError("selected counts must be finite nonnegative integers")
    if kind not in "iuf" or (values < 0).any() or (values > _MAX_TOTAL).any():
        raise ValueError("selected counts must be finite nonnegative integers within the exact count range")
    return values.astype(np.int64, copy=False)


def _selected_counts(counts, gene_names, selected_genes):
    gene_names = _names(gene_names, "gene_names")
    sparse = sp.issparse(counts)
    if sparse and counts.format != "csr":
        raise ValueError("counts must be dense or CSR")
    if not sparse and not isinstance(counts, np.ndarray):
        # Preserve the values of mixed integer/float input before validation.
        counts = np.asarray(counts, dtype=object)
    if counts.ndim != 2 or counts.shape[1] != len(gene_names):
        raise ValueError("counts must be a cell-by-gene matrix matching gene_names")
    index = {gene: i for i, gene in enumerate(gene_names)}
    try:
        columns = [index[gene] for gene in selected_genes]
    except KeyError as error:
        raise ValueError(f"selected gene {error.args[0]!r} is missing from gene_names") from None

    if sparse:
        # Check the original buffers before SciPy can cast the metadata.
        if counts.indices.dtype.kind not in "iu" or counts.indptr.dtype.kind not in "iu":
            raise ValueError("CSR indices and indptr must have integer dtypes")
        indptr = counts.indptr
        if np.any(indptr[1:] < indptr[:-1]):
            raise ValueError("CSR indptr must be nondecreasing")
        # Validate the CSR structure on a separate wrapper before indexing.
        counts = sp.csr_matrix(counts, copy=False)
        counts.check_format(full_check=True)
        # SciPy column indexing needs float32 or wider for floating data.
        # Widen only the buffer so duplicates remain available for validation.
        if counts.dtype == np.float16:
            counts.data = counts.data.astype(np.float32)
        # Column indexing copies the CSR storage and retains raw duplicates.
        # Widen validated values before summing to avoid integer wraparound.
        X = counts[:, columns]
        X.data = _integer_counts(X.data)
    else:
        X = sp.csr_matrix(_integer_counts(counts[:, columns]))
    largest = int(X.data.max(initial=0))
    if largest:
        # Most rows are safe by the entry bound alone. Check the remaining
        # rows exactly in Python before any fixed-width sparse reduction.
        for row in np.flatnonzero(np.diff(X.indptr) > _MAX_TOTAL // largest):
            start, end = X.indptr[row:row + 2]
            if sum(map(int, X.data[start:end])) > _MAX_TOTAL:
                raise ValueError("a selected row total exceeds the exact count range")
    X.sum_duplicates()
    X.eliminate_zeros()
    return X
