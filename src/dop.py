"""Métricas de Diluição de Precisão (DOP) e condicionamento espectral de G.

Calcula a matriz de covariância normalizada Q = (G^T G)^{-1}, as métricas
GDOP, PDOP e HDOP, os valores singulares de G e o número de condição kappa_2(G).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class MetricasDOP:
    """Agrupa métricas geométricas e espectrais associadas à matriz G."""

    gdop: float
    pdop: float
    hdop: float
    kappa2_g: float
    valores_singulares: NDArray[np.float64]
    gdop_svd: float


def calcular_matriz_q(G: NDArray[np.float64]) -> NDArray[np.float64]:
    """Calcula a matriz Q = (G^T G)^{-1} de dimensão (4, 4).

    Parâmetros
    ----------
    G : NDArray[np.float64]
        Matriz de geometria de forma (n, 4), com n >= 4.

    Retorna
    -------
    NDArray[np.float64]
        Matriz simétrica Q de forma (4, 4).
    """
    G_arr = np.asarray(G, dtype=np.float64)
    if G_arr.ndim != 2 or G_arr.shape[1] != 4:
        raise ValueError(f"G deve ter forma (n, 4); recebido {G_arr.shape}.")
    if G_arr.shape[0] < 4:
        raise ValueError(f"São necessários pelo menos 4 satélites; recebido {G_arr.shape[0]}.")
    return np.linalg.inv(G_arr.T @ G_arr)


def calcular_dop_e_condicao(G: NDArray[np.float64]) -> MetricasDOP:
    """Calcula GDOP, PDOP, HDOP, valores singulares de G e kappa_2(G).

    Definições:
    - GDOP = sqrt(tr(Q))
    - PDOP = sqrt(Q_11 + Q_22 + Q_33)
    - HDOP = sqrt(Q_11 + Q_22)
    - kappa_2(G) = sigma_max / sigma_min
    - gdop_svd = sqrt(sum(sigma_i^(-2)))

    Parâmetros
    ----------
    G : NDArray[np.float64]
        Matriz de geometria de forma (n, 4).

    Retorna
    -------
    MetricasDOP
        Estrutura com todas as métricas geométricas e espectrais.
    """
    G_arr = np.asarray(G, dtype=np.float64)
    Q = calcular_matriz_q(G_arr)

    gdop = float(np.sqrt(np.trace(Q)))
    pdop = float(np.sqrt(Q[0, 0] + Q[1, 1] + Q[2, 2]))
    hdop = float(np.sqrt(Q[0, 0] + Q[1, 1]))

    valores_singulares = np.linalg.svd(G_arr, compute_uv=False)
    kappa2_g = float(valores_singulares[0] / valores_singulares[-1])
    gdop_svd = float(np.sqrt(np.sum(valores_singulares ** (-2))))

    return MetricasDOP(
        gdop=gdop,
        pdop=pdop,
        hdop=hdop,
        kappa2_g=kappa2_g,
        valores_singulares=valores_singulares,
        gdop_svd=gdop_svd,
    )
