"""Solvers lineares próprios para o problema de mínimos quadrados G @ delta ~ r.

Implementa as três vias exigidas no Eixo B (suportando np.float64 e np.float32
sem promoção implícita de precisão):
1. Equações Normais (G^T G delta = G^T r) resolvidas por eliminação gaussiana
   com pivoteamento parcial.
2. Fatoração QR por reflexões de Householder + retrossubstituição (QR principal).
3. Fatoração QR por Gram–Schmidt modificado (MGS) + retrossubstituição.

Referências de base: Strang & Borre (1997); Burden, Faires & Burden (2016).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

SolverNome = Literal["ne", "qr_hh", "qr_mgs"]


def substituicao_regressiva(R: NDArray, y: NDArray) -> NDArray:
    """Resolve sistema triangular superior R @ x = y preservando o dtype de entrada.

    Parâmetros
    ----------
    R : NDArray
        Matriz triangular superior (k, k).
    y : NDArray
        Vetor do lado direito (k,).

    Retorna
    -------
    NDArray
        Vetor solução x de forma (k,) no mesmo dtype de R e y.
    """
    R_arr = np.asarray(R)
    dtype = R_arr.dtype
    y_arr = np.asarray(y, dtype=dtype)
    k = R_arr.shape[0]
    if R_arr.shape != (k, k) or y_arr.shape != (k,):
        raise ValueError(f"Dimensões incompatíveis: R={R_arr.shape}, y={y_arr.shape}.")

    x = np.zeros(k, dtype=dtype)
    zero = dtype.type(0.0)
    for i in range(k - 1, -1, -1):
        diag = R_arr[i, i]
        if diag == zero or not np.isfinite(diag):
            raise np.linalg.LinAlgError(f"Matriz R singular na linha {i}.")
        soma = np.dot(R_arr[i, i + 1 :], x[i + 1 :]) if i + 1 < k else zero
        x[i] = dtype.type((y_arr[i] - soma) / diag)
    return x


def eliminacao_gaussiana_pivoteamento(A: NDArray, b: NDArray) -> NDArray:
    """Resolve sistema quadrado A @ x = b por eliminação gaussiana com pivoteamento parcial.

    Parâmetros
    ----------
    A : NDArray
        Matriz quadrada (k, k).
    b : NDArray
        Vetor do lado direito (k,).

    Retorna
    -------
    NDArray
        Vetor solução x de forma (k,) preservando o dtype de entrada.
    """
    A_arr = np.array(A, copy=True)
    dtype = A_arr.dtype
    b_arr = np.array(b, dtype=dtype, copy=True)
    k = A_arr.shape[0]
    if A_arr.shape != (k, k) or b_arr.shape != (k,):
        raise ValueError(f"Dimensões incompatíveis: A={A_arr.shape}, b={b_arr.shape}.")

    zero = dtype.type(0.0)
    for col in range(k - 1):
        pivo_rel = int(np.argmax(np.abs(A_arr[col:, col])))
        pivo_idx = col + pivo_rel
        pivo_val = A_arr[pivo_idx, col]
        if pivo_val == zero or not np.isfinite(pivo_val):
            raise np.linalg.LinAlgError(f"Matriz singular na coluna {col}.")

        if pivo_idx != col:
            A_arr[[col, pivo_idx]] = A_arr[[pivo_idx, col]]
            b_arr[[col, pivo_idx]] = b_arr[[pivo_idx, col]]

        for row in range(col + 1, k):
            fator = dtype.type(A_arr[row, col] / A_arr[col, col])
            A_arr[row, col:] = A_arr[row, col:] - fator * A_arr[col, col:]
            A_arr[row, col] = zero
            b_arr[row] = dtype.type(b_arr[row] - fator * b_arr[col])

    if A_arr[k - 1, k - 1] == zero or not np.isfinite(A_arr[k - 1, k - 1]):
        raise np.linalg.LinAlgError("Matriz singular na última linha.")

    return substituicao_regressiva(A_arr, b_arr)


def solve_normal_equations(G: NDArray, r: NDArray) -> NDArray:
    """Resolve min ||G @ delta - r||_2 via equações normais G^T G delta = G^T r.

    Parâmetros
    ----------
    G : NDArray
        Matriz de geometria (n, 4).
    r : NDArray
        Vetor de resíduos (n,).

    Retorna
    -------
    NDArray
        Vetor passo delta (4,) no mesmo dtype de G.
    """
    G_arr = np.asarray(G)
    dtype = G_arr.dtype
    r_arr = np.asarray(r, dtype=dtype)
    GtG = (G_arr.T @ G_arr).astype(dtype, copy=False)
    Gtr = (G_arr.T @ r_arr).astype(dtype, copy=False)
    return eliminacao_gaussiana_pivoteamento(GtG, Gtr)


def qr_householder(G: NDArray) -> tuple[NDArray, NDArray]:
    """Calcula fatoração QR reduzida (n, 4) = (n, 4) @ (4, 4) por reflexões de Householder.

    Parâmetros
    ----------
    G : NDArray
        Matriz de geometria (n, 4), com n >= 4.

    Retorna
    -------
    tuple[NDArray, NDArray]
        Par (Q, R) no mesmo dtype de G.
    """
    G_arr = np.asarray(G)
    dtype = G_arr.dtype
    n, m = G_arr.shape
    if n < m:
        raise ValueError(f"G deve ter n >= m; recebido {G_arr.shape}.")

    R = np.array(G_arr, dtype=dtype, copy=True)
    Q = np.eye(n, dtype=dtype)
    zero = dtype.type(0.0)
    two = dtype.type(2.0)

    for k in range(m):
        x = R[k:, k]
        norm_x = dtype.type(np.linalg.norm(x))
        if norm_x == zero:
            continue
        sinal = dtype.type(1.0) if x[0] >= zero else dtype.type(-1.0)
        v = x.copy()
        v[0] = dtype.type(v[0] + sinal * norm_x)
        v_norm = dtype.type(np.linalg.norm(v))
        if v_norm == zero:
            continue
        v = (v / v_norm).astype(dtype, copy=False)

        # Aplica reflexão (I - 2 v v^T) à esquerda de R[k:, k:]
        vT_R = (v @ R[k:, k:]).astype(dtype, copy=False)
        R[k:, k:] = (R[k:, k:] - two * np.outer(v, vT_R)).astype(dtype, copy=False)
        if k + 1 < n:
            R[k + 1 :, k] = zero

        # Acumula reflexão à direita em Q[:, k:]
        Q_v = (Q[:, k:] @ v).astype(dtype, copy=False)
        Q[:, k:] = (Q[:, k:] - two * np.outer(Q_v, v)).astype(dtype, copy=False)

    return Q[:, :m].astype(dtype, copy=False), R[:m, :m].astype(dtype, copy=False)


def solve_qr_householder(G: NDArray, r: NDArray) -> tuple[NDArray, NDArray]:
    """Resolve min ||G @ delta - r||_2 via QR por Householder.

    Retorna
    -------
    tuple[NDArray, NDArray]
        Par (delta, Q) para permitir auditoria da ortogonalidade ||Q^T Q - I||_2.
    """
    G_arr = np.asarray(G)
    dtype = G_arr.dtype
    r_arr = np.asarray(r, dtype=dtype)
    Q, R = qr_householder(G_arr)
    y = (Q.T @ r_arr).astype(dtype, copy=False)
    delta = substituicao_regressiva(R, y)
    return delta, Q


def qr_mgs(G: NDArray) -> tuple[NDArray, NDArray]:
    """Calcula fatoração QR reduzida (n, 4) = (n, 4) @ (4, 4) por Gram–Schmidt modificado.

    Parâmetros
    ----------
    G : NDArray
        Matriz de geometria (n, 4), com n >= 4.

    Retorna
    -------
    tuple[NDArray, NDArray]
        Par (Q, R) no mesmo dtype de G.
    """
    G_arr = np.asarray(G)
    dtype = G_arr.dtype
    n, m = G_arr.shape
    if n < m:
        raise ValueError(f"G deve ter n >= m; recebido {G_arr.shape}.")

    V = np.array(G_arr, dtype=dtype, copy=True)
    Q = np.zeros((n, m), dtype=dtype)
    R = np.zeros((m, m), dtype=dtype)
    zero = dtype.type(0.0)

    for j in range(m):
        norm_vj = dtype.type(np.linalg.norm(V[:, j]))
        if norm_vj == zero or not np.isfinite(norm_vj):
            raise np.linalg.LinAlgError(f"Coluna {j} linearmente dependente no MGS.")
        R[j, j] = norm_vj
        Q[:, j] = (V[:, j] / norm_vj).astype(dtype, copy=False)
        for k in range(j + 1, m):
            r_jk = dtype.type(np.dot(Q[:, j], V[:, k]))
            R[j, k] = r_jk
            V[:, k] = (V[:, k] - r_jk * Q[:, j]).astype(dtype, copy=False)

    return Q, R


def solve_qr_mgs(G: NDArray, r: NDArray) -> tuple[NDArray, NDArray]:
    """Resolve min ||G @ delta - r||_2 via QR por Gram–Schmidt modificado.

    Retorna
    -------
    tuple[NDArray, NDArray]
        Par (delta, Q) para permitir auditoria da ortogonalidade ||Q^T Q - I||_2.
    """
    G_arr = np.asarray(G)
    dtype = G_arr.dtype
    r_arr = np.asarray(r, dtype=dtype)
    Q, R = qr_mgs(G_arr)
    y = (Q.T @ r_arr).astype(dtype, copy=False)
    delta = substituicao_regressiva(R, y)
    return delta, Q


def erro_ortogonalidade(Q: NDArray) -> float:
    """Calcula ||Q^T Q - I||_2 em float64 para diagnóstico de perda de ortogonalidade."""
    Q64 = np.asarray(Q, dtype=np.float64)
    m = Q64.shape[1]
    return float(np.linalg.norm(Q64.T @ Q64 - np.eye(m, dtype=np.float64), ord=2))


def resolver_passo(G: NDArray, r: NDArray, metodo: SolverNome = "qr_hh") -> NDArray:
    """Despachante unificado para os solvers lineares ('ne', 'qr_hh', 'qr_mgs')."""
    if metodo == "ne":
        return solve_normal_equations(G, r)
    if metodo == "qr_hh":
        delta, _ = solve_qr_householder(G, r)
        return delta
    if metodo == "qr_mgs":
        delta, _ = solve_qr_mgs(G, r)
        return delta
    raise ValueError(f"Método linear desconhecido: {metodo!r}.")
