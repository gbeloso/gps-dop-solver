"""Solver não linear de Gauss–Newton para trilateração de pseudodistâncias GPS.

Resolve iterativamente o sistema não linear rho_i = ||x - s_i|| + b + eps_i
linearizando em torno de (x_k, b_k) e resolvendo G @ delta ~ r a cada passo.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from src.geometry import montar_sistema_linear
from src.solvers import SolverNome, resolver_passo

MotivoParada = Literal["tol_passo", "max_iter", "matriz_singular", "divergencia"]


@dataclass(frozen=True)
class RegistroIteracao:
    """Registro de uma iteração individual do método de Gauss–Newton."""

    iteracao: int
    x_m: NDArray[np.float64]
    b_m: float
    delta_norm_m: float
    residuo_norm_m: float


@dataclass(frozen=True)
class ResultadoGaussNewton:
    """Resultado completo da execução de Gauss–Newton."""

    x_m: NDArray[np.float64]
    b_m: float
    convergiu: bool
    motivo_parada: MotivoParada
    iteracoes: int
    historico: list[RegistroIteracao]


def resolver_gauss_newton(
    satelites_m: NDArray[np.float64],
    rho_m: NDArray[np.float64],
    x_inicial_m: NDArray[np.float64],
    b_inicial_m: float = 0.0,
    metodo_linear: SolverNome = "qr_hh",
    dtype: np.dtype | type = np.float64,
    tol_passo_m: float = 1e-6,
    max_iter: int = 50,
) -> ResultadoGaussNewton:
    """Executa o método de Gauss–Newton para estimar (x, b) em metros.

    Parâmetros
    ----------
    satelites_m : NDArray[np.float64]
        Posições dos satélites em metros, forma (n, 3).
    rho_m : NDArray[np.float64]
        Pseudodistâncias medidas em metros, forma (n,).
    x_inicial_m : NDArray[np.float64]
        Chute inicial de posição em metros, forma (3,).
    b_inicial_m : float, opcional
        Chute inicial do viés do relógio em metros.
    metodo_linear : SolverNome, opcional
        Solver linear usado a cada iteração ('ne', 'qr_hh' ou 'qr_mgs').
    dtype : dtype | type, opcional
        Precisão aritmética das operações lineares internas.
    tol_passo_m : float, opcional
        Tolerância na norma do passo ||delta||_2 (em metros) para parada.
    max_iter : int, opcional
        Número máximo de iterações permitido.

    Retorna
    -------
    ResultadoGaussNewton
        Estimativa final, status de convergência e histórico completo por iteração.
    """
    s = np.asarray(satelites_m, dtype=np.float64)
    rho = np.asarray(rho_m, dtype=np.float64)
    x_est = np.array(x_inicial_m, dtype=np.float64, copy=True)
    b_est = float(b_inicial_m)

    historico: list[RegistroIteracao] = []

    for it in range(1, max_iter + 1):
        try:
            G, r = montar_sistema_linear(s, rho, x_est, b_est, dtype=dtype)
        except ValueError:
            return ResultadoGaussNewton(
                x_m=x_est,
                b_m=b_est,
                convergiu=False,
                motivo_parada="divergencia",
                iteracoes=it - 1,
                historico=historico,
            )

        res_norm = float(np.linalg.norm(r.astype(np.float64)))

        try:
            delta = resolver_passo(G, r, metodo=metodo_linear)
        except np.linalg.LinAlgError:
            return ResultadoGaussNewton(
                x_m=x_est,
                b_m=b_est,
                convergiu=False,
                motivo_parada="matriz_singular",
                iteracoes=it,
                historico=historico,
            )

        delta64 = np.asarray(delta, dtype=np.float64)
        if not np.all(np.isfinite(delta64)):
            return ResultadoGaussNewton(
                x_m=x_est,
                b_m=b_est,
                convergiu=False,
                motivo_parada="divergencia",
                iteracoes=it,
                historico=historico,
            )

        delta_norm = float(np.linalg.norm(delta64))
        x_est = x_est + delta64[:3]
        b_est = b_est + float(delta64[3])

        historico.append(
            RegistroIteracao(
                iteracao=it,
                x_m=x_est.copy(),
                b_m=b_est,
                delta_norm_m=delta_norm,
                residuo_norm_m=res_norm,
            )
        )

        if delta_norm < tol_passo_m:
            return ResultadoGaussNewton(
                x_m=x_est,
                b_m=b_est,
                convergiu=True,
                motivo_parada="tol_passo",
                iteracoes=it,
                historico=historico,
            )

    return ResultadoGaussNewton(
        x_m=x_est,
        b_m=b_est,
        convergiu=False,
        motivo_parada="max_iter",
        iteracoes=max_iter,
        historico=historico,
    )
