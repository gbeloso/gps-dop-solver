"""Simulação de Monte Carlo para propagação de ruído nas pseudodistâncias.

Gera N realizações independentes com np.random.default_rng(seed) e ruído
gaussiano eps_i ~ N(0, sigma^2) em metros, avaliando:
- Raiz do traço do bloco 3x3 da covariância empírica (posição 3D),
- Raiz do traço do bloco 2x2 da covariância empírica (horizontal 2D),
- Raiz do traço completo 4x4 da covariância empírica (posição + viés),
- RMSE direto sqrt(mean(||x_hat - x_real||^2)) e viés médio empírico,
- Curva de convergência do erro empírico em função do número de realizações N.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.dop import calcular_dop_e_condicao
from src.gauss_newton import resolver_gauss_newton
from src.geometry import construir_matriz_g, simular_pseudodistancias
from src.solvers import SolverNome


@dataclass(frozen=True)
class PontoCurvaN:
    """Um ponto da curva de convergência do erro de posição em função de N."""

    n_amostras: int
    rmse_cov_pos_m: float
    rmse_direto_pos_m: float
    pdop_sigma_m: float
    erro_relativo_cov_pct: float


@dataclass(frozen=True)
class ResumoMonteCarlo:
    """Estatísticas agregadas de um experimento de Monte Carlo."""

    n_realizacoes: int
    n_convergidas: int
    sigma_m: float
    seed: int
    rmse_cov_pos_m: float
    rmse_cov_horiz_m: float
    rmse_cov_4d_m: float
    rmse_direto_pos_m: float
    vies_medio_pos_m: float
    pdop_sigma_m: float
    hdop_sigma_m: float
    gdop_sigma_m: float
    erro_relativo_pdop_pct: float
    erro_relativo_hdop_pct: float
    erro_relativo_gdop_pct: float
    media_iteracoes: float
    curva_n: list[PontoCurvaN]


def _grade_padrao_n(n_max: int) -> list[int]:
    """Constrói grade crescente de tamanhos amostrais N para a curva erro vs. N."""
    candidatos = [
        10, 20, 30, 50, 75, 100, 150, 200, 300, 500,
        750, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000,
        7500, 10000,
    ]
    grade = [k for k in candidatos if 2 <= k < n_max]
    if n_max >= 2:
        grade.append(n_max)
    return grade


def executar_montecarlo(
    satelites_m: NDArray[np.float64],
    x_real_m: NDArray[np.float64],
    b_real_m: float,
    sigma_m: float,
    n_realizacoes: int = 5_000,
    seed: int = 42,
    metodo_linear: SolverNome = "qr_hh",
    x_inicial_m: NDArray[np.float64] | None = None,
    b_inicial_m: float = 0.0,
    tol_passo_m: float = 1e-6,
    max_iter: int = 50,
    grade_n: list[int] | None = None,
) -> ResumoMonteCarlo:
    """Executa simulação de Monte Carlo para uma constelação fixa de satélites.

    Parâmetros
    ----------
    satelites_m : NDArray[np.float64]
        Posições dos satélites em metros, forma (n, 3).
    x_real_m : NDArray[np.float64]
        Posição verdadeira do receptor em metros, forma (3,).
    b_real_m : float
        Viés verdadeiro do relógio em metros.
    sigma_m : float
        Desvio-padrão do ruído gaussiano nas pseudodistâncias em metros.
    n_realizacoes : int, opcional
        Número de realizações de Monte Carlo (padrão: 5_000).
    seed : int, opcional
        Semente para np.random.default_rng.
    metodo_linear : SolverNome, opcional
        Solver linear usado no Gauss–Newton ('qr_hh', 'qr_mgs' ou 'ne').
    x_inicial_m : NDArray[np.float64] | None, opcional
        Chute inicial de posição em metros; se None, usa (0, 0, 0) (centro da Terra).
    b_inicial_m : float, opcional
        Chute inicial do viés em metros (padrão: 0.0).
    tol_passo_m : float, opcional
        Critério de parada do passo em metros.
    max_iter : int, opcional
        Limite de iterações por realização.
    grade_n : list[int] | None, opcional
        Lista de tamanhos amostrais N para a curva erro vs. N.

    Retorna
    -------
    ResumoMonteCarlo
        Métricas empíricas (via covariância e RMSE direto) e curva erro vs. N.
    """
    s = np.asarray(satelites_m, dtype=np.float64)
    x_real = np.asarray(x_real_m, dtype=np.float64)
    x0 = np.zeros(3, dtype=np.float64) if x_inicial_m is None else np.asarray(x_inicial_m, dtype=np.float64)
    n_sats = s.shape[0]

    G_true = construir_matriz_g(s, x_real)
    metricas = calcular_dop_e_condicao(G_true)
    pdop_sigma = metricas.pdop * sigma_m
    hdop_sigma = metricas.hdop * sigma_m
    gdop_sigma = metricas.gdop * sigma_m

    rng = np.random.default_rng(seed)
    ruidos = rng.normal(loc=0.0, scale=sigma_m, size=(n_realizacoes, n_sats))

    erros_4d = np.empty((n_realizacoes, 4), dtype=np.float64)
    n_conv = 0
    total_iters = 0

    for idx in range(n_realizacoes):
        rho = simular_pseudodistancias(s, x_real, b_real_m, ruido_m=ruidos[idx])
        res = resolver_gauss_newton(
            satelites_m=s,
            rho_m=rho,
            x_inicial_m=x0,
            b_inicial_m=b_inicial_m,
            metodo_linear=metodo_linear,
            dtype=np.float64,
            tol_passo_m=tol_passo_m,
            max_iter=max_iter,
        )
        if res.convergiu:
            erros_4d[n_conv, :3] = res.x_m - x_real
            erros_4d[n_conv, 3] = res.b_m - b_real_m
            n_conv += 1
            total_iters += res.iteracoes

    erros_validos = erros_4d[:n_conv]
    if n_conv < 2:
        raise RuntimeError(f"Apenas {n_conv} realizações convergiram; impossível estimar covariância.")

    cov_emp = np.cov(erros_validos, rowvar=False, ddof=1)
    rmse_cov_pos = float(np.sqrt(np.trace(cov_emp[:3, :3])))
    rmse_cov_horiz = float(np.sqrt(np.trace(cov_emp[:2, :2])))
    rmse_cov_4d = float(np.sqrt(np.trace(cov_emp)))
    rmse_direto_pos = float(np.sqrt(np.mean(np.sum(erros_validos[:, :3] ** 2, axis=1))))
    vies_medio_pos = float(np.linalg.norm(np.mean(erros_validos[:, :3], axis=0)))

    grade = _grade_padrao_n(n_conv) if grade_n is None else [k for k in grade_n if 2 <= k <= n_conv]
    curva_n: list[PontoCurvaN] = []
    for k in grade:
        sub = erros_validos[:k]
        cov_k = np.cov(sub, rowvar=False, ddof=1)
        rmse_cov_k = float(np.sqrt(np.trace(cov_k[:3, :3])))
        rmse_dir_k = float(np.sqrt(np.mean(np.sum(sub[:, :3] ** 2, axis=1))))
        err_rel_k = 100.0 * (rmse_cov_k - pdop_sigma) / pdop_sigma
        curva_n.append(
            PontoCurvaN(
                n_amostras=k,
                rmse_cov_pos_m=rmse_cov_k,
                rmse_direto_pos_m=rmse_dir_k,
                pdop_sigma_m=pdop_sigma,
                erro_relativo_cov_pct=err_rel_k,
            )
        )

    return ResumoMonteCarlo(
        n_realizacoes=n_realizacoes,
        n_convergidas=n_conv,
        sigma_m=sigma_m,
        seed=seed,
        rmse_cov_pos_m=rmse_cov_pos,
        rmse_cov_horiz_m=rmse_cov_horiz,
        rmse_cov_4d_m=rmse_cov_4d,
        rmse_direto_pos_m=rmse_direto_pos,
        vies_medio_pos_m=vies_medio_pos,
        pdop_sigma_m=pdop_sigma,
        hdop_sigma_m=hdop_sigma,
        gdop_sigma_m=gdop_sigma,
        erro_relativo_pdop_pct=100.0 * (rmse_cov_pos - pdop_sigma) / pdop_sigma,
        erro_relativo_hdop_pct=100.0 * (rmse_cov_horiz - hdop_sigma) / hdop_sigma,
        erro_relativo_gdop_pct=100.0 * (rmse_cov_4d - gdop_sigma) / gdop_sigma,
        media_iteracoes=total_iters / n_conv,
        curva_n=curva_n,
    )
