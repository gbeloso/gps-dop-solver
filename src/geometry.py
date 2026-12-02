"""Modelagem geométrica do problema de trilateração GPS em metros.

Define constantes padronizadas em unidades do SI (metros e graus), conversão de
coordenadas angulares (azimute, elevação) para versores direção, posicionamento
orbital de satélites, construção da matriz de geometria G e cálculo de
pseudodistâncias e resíduos.

Convenções principais:
- Todas as distâncias, posições, ruídos e viés de relógio b estão em metros.
- Ângulos de entrada (azimute, elevação) estão em graus.
- Posição verdadeira padrão do receptor: Polo Norte (0, 0, R_TERRA_M), para que
  o plano horizontal local coincida com (x1, x2) e a vertical com +x3.
- Linhas da matriz de geometria: G_i = [-u_i^T, 1], com u_i = (s_i - x_k) / ||s_i - x_k||.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# Constantes físicas e experimentais padronizadas (metros)
R_TERRA_M: float = 6_371_000.0
R_ORBITA_M: float = 26_560_000.0
E_MAX_ORBITA: float = 0.02
B_REAL_PADRAO_M: float = 3_000.0
SIGMA_VALIDACAO_M: float = 5.0
CHUTE_10KM_M: float = 10_000.0

# Sementes fixas por eixo (np.random.default_rng)
SEED_VALIDACAO_MC: int = 42
SEED_EIXO_A: int = 101
SEED_EIXO_B: int = 202
SEED_EIXO_C: int = 303

# Constelações obrigatórias de validação: lista de (azimute_deg, elevacao_deg)
CONSTELACAO_BOA_DEG: tuple[tuple[float, float], ...] = (
    (0.0, 85.0),
    (0.0, 15.0),
    (120.0, 15.0),
    (240.0, 15.0),
)
CONSTELACAO_RUIM_DEG: tuple[tuple[float, float], ...] = (
    (10.0, 70.0),
    (25.0, 75.0),
    (40.0, 72.0),
    (55.0, 68.0),
)


def az_el_para_versor(azimute_deg: float, elevacao_deg: float) -> NDArray[np.float64]:
    """Converte azimute e elevação (em graus) no versor unitário u_i.

    Parâmetros
    ----------
    azimute_deg : float
        Azimute em graus (sentido horário a partir do eixo +x2 / Norte local).
    elevacao_deg : float
        Elevação em graus acima do plano horizontal local (x1, x2).

    Retorna
    -------
    NDArray[np.float64]
        Versor 3D unitário apontando do receptor para o satélite.
    """
    az_rad = np.deg2rad(float(azimute_deg))
    el_rad = np.deg2rad(float(elevacao_deg))
    cos_el = np.cos(el_rad)
    return np.array(
        [cos_el * np.sin(az_rad), cos_el * np.cos(az_rad), np.sin(el_rad)],
        dtype=np.float64,
    )


def satelite_na_orbita(
    x_ref_m: NDArray[np.float64],
    u_i: NDArray[np.float64],
    raio_orbita_m: float = R_ORBITA_M,
) -> NDArray[np.float64]:
    """Posiciona um satélite na esfera orbital de raio dado na direção u_i.

    Resolve ||x_ref_m + d * u_i|| = raio_orbita_m para o escalar d > 0.

    Parâmetros
    ----------
    x_ref_m : NDArray[np.float64]
        Posição de referência do receptor em metros, forma (3,).
    u_i : NDArray[np.float64]
        Versor unitário do receptor ao satélite, forma (3,).
    raio_orbita_m : float, opcional
        Raio orbital em metros (padrão: R_ORBITA_M).

    Retorna
    -------
    NDArray[np.float64]
        Coordenadas cartesianas s_i do satélite em metros, forma (3,).
    """
    x_ref = np.asarray(x_ref_m, dtype=np.float64)
    u = np.asarray(u_i, dtype=np.float64)
    u_norm = np.linalg.norm(u)
    if u_norm == 0.0:
        raise ValueError("O versor u_i não pode ser o vetor nulo.")
    u = u / u_norm

    r_orb = float(raio_orbita_m)
    x_norm_sq = float(np.dot(x_ref, x_ref))
    if r_orb <= np.sqrt(x_norm_sq):
        raise ValueError("raio_orbita_m deve ser estritamente maior que ||x_ref_m||.")

    b_coef = float(np.dot(x_ref, u))
    c_coef = x_norm_sq - r_orb * r_orb
    disc = b_coef * b_coef - c_coef
    d = -b_coef + np.sqrt(disc)
    return x_ref + d * u


def gerar_constelacao_por_az_el(
    angulos_deg: tuple[tuple[float, float], ...] | list[tuple[float, float]],
    x_ref_m: NDArray[np.float64] | None = None,
    raio_orbita_m: float = R_ORBITA_M,
    ordenar: bool = False,
) -> NDArray[np.float64]:
    """Gera matriz S (n, 3) de satélites em metros a partir de pares (azimute, elevação).

    Parâmetros
    ----------
    angulos_deg : sequência de (float, float)
        Lista de pares (azimute_deg, elevacao_deg).
    x_ref_m : NDArray[np.float64] | None, opcional
        Posição do receptor em metros; se None, usa (0, 0, R_TERRA_M).
    raio_orbita_m : float, opcional
        Raio orbital em metros.
    ordenar : bool, opcional
        Se True, ordena de forma determinística por (elevacao_deg, azimute_deg).
        Para os casos de validação obrigatórios, manter False para preservar a
        ordem exata do enunciado.

    Retorna
    -------
    NDArray[np.float64]
        Posições dos satélites em metros, forma (n, 3).
    """
    x_ref = (
        np.array([0.0, 0.0, R_TERRA_M], dtype=np.float64)
        if x_ref_m is None
        else np.asarray(x_ref_m, dtype=np.float64)
    )
    lista_angulos = list(angulos_deg)
    if ordenar:
        lista_angulos.sort(key=lambda par: (par[1], par[0]))

    satelites = [
        satelite_na_orbita(x_ref, az_el_para_versor(az, el), raio_orbita_m=raio_orbita_m)
        for az, el in lista_angulos
    ]
    return np.vstack(satelites).astype(np.float64, copy=False)


def construir_matriz_g(
    satelites_m: NDArray[np.float64],
    x_est_m: NDArray[np.float64],
    dtype: np.dtype | type = np.float64,
) -> NDArray:
    """Constrói a matriz de geometria G (n x 4) com linhas G_i = [-u_i^T, 1].

    Parâmetros
    ----------
    satelites_m : NDArray[np.float64]
        Posições dos satélites em metros, forma (n, 3).
    x_est_m : NDArray[np.float64]
        Posição de avaliação do receptor em metros, forma (3,).
    dtype : dtype | type, opcional
        Precisão numérica de saída (np.float64 ou np.float32).

    Retorna
    -------
    NDArray
        Matriz de geometria G de forma (n, 4) no dtype especificado.
    """
    s = np.asarray(satelites_m, dtype=dtype)
    x = np.asarray(x_est_m, dtype=dtype)
    if s.ndim != 2 or s.shape[1] != 3:
        raise ValueError(f"satelites_m deve ter forma (n, 3); recebido {s.shape}.")
    if x.shape != (3,):
        raise ValueError(f"x_est_m deve ter forma (3,); recebido {x.shape}.")

    diff = s - x
    dist = np.linalg.norm(diff, axis=1, keepdims=True)
    if np.any(dist == 0.0):
        raise ValueError("x_est_m coincide com a posição de pelo menos um satélite.")

    u = diff / dist
    ones = np.ones((s.shape[0], 1), dtype=dtype)
    return np.hstack([-u, ones]).astype(dtype, copy=False)


def simular_pseudodistancias(
    satelites_m: NDArray[np.float64],
    x_real_m: NDArray[np.float64],
    b_real_m: float,
    ruido_m: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Calcula pseudodistâncias rho_i = ||x_real - s_i|| + b_real + eps_i (em metros).

    Parâmetros
    ----------
    satelites_m : NDArray[np.float64]
        Posições dos satélites em metros, forma (n, 3).
    x_real_m : NDArray[np.float64]
        Posição verdadeira do receptor em metros, forma (3,).
    b_real_m : float
        Viés verdadeiro do relógio (já multiplicado por c) em metros.
    ruido_m : NDArray[np.float64] | None, opcional
        Vetor de ruído em metros, forma (n,); se None, assume ruído nulo.

    Retorna
    -------
    NDArray[np.float64]
        Vetor de pseudodistâncias medidas em metros, forma (n,).
    """
    s = np.asarray(satelites_m, dtype=np.float64)
    x = np.asarray(x_real_m, dtype=np.float64)
    dist = np.linalg.norm(s - x, axis=1)
    rho = dist + float(b_real_m)
    if ruido_m is not None:
        ruido = np.asarray(ruido_m, dtype=np.float64)
        if ruido.shape != (s.shape[0],):
            raise ValueError(f"ruido_m deve ter forma ({s.shape[0]},); recebido {ruido.shape}.")
        rho = rho + ruido
    return rho


def montar_sistema_linear(
    satelites_m: NDArray[np.float64],
    rho_m: NDArray[np.float64],
    x_est_m: NDArray[np.float64],
    b_est_m: float,
    dtype: np.dtype | type = np.float64,
) -> tuple[NDArray, NDArray]:
    """Monta a matriz de geometria G e o vetor de resíduos r no passo k.

    Cada linha i de G é [-u_i^T, 1], com u_i = (s_i - x_est) / ||s_i - x_est||,
    e r_i = rho_i - (||x_est - s_i|| + b_est).

    Parâmetros
    ----------
    satelites_m : NDArray[np.float64]
        Posições dos satélites em metros, forma (n, 3).
    rho_m : NDArray[np.float64]
        Pseudodistâncias medidas em metros, forma (n,).
    x_est_m : NDArray[np.float64]
        Estimativa atual da posição em metros, forma (3,).
    b_est_m : float
        Estimativa atual do viés do relógio em metros.
    dtype : dtype | type, opcional
        Precisão numérica de saída (np.float64 ou np.float32).

    Retorna
    -------
    tuple[NDArray, NDArray]
        Par (G, r) com formas (n, 4) e (n,) no dtype especificado.
    """
    s = np.asarray(satelites_m, dtype=dtype)
    rho = np.asarray(rho_m, dtype=dtype)
    x = np.asarray(x_est_m, dtype=dtype)
    b = np.asarray(b_est_m, dtype=dtype)

    G = construir_matriz_g(s, x, dtype=dtype)
    dist = np.linalg.norm(s - x, axis=1)
    r = (rho - (dist + b)).astype(dtype, copy=False)
    return G, r
