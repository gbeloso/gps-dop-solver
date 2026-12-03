"""Experimentos do Eixo B (Equações Normais vs. Fatoração QR).

Compara as três implementações próprias de src.solvers (sem uso de
numpy.linalg.lstsq nem numpy.linalg.qr nos métodos comparados):
  (a) 'ne'     — Equações Normais (eliminação gaussiana com pivoteamento parcial);
  (b) 'qr_hh'  — Fatoração QR por reflexões de Householder (QR principal);
  (c) 'qr_mgs' — Fatoração QR por Gram–Schmidt modificado (terceira curva).

Roda em np.float32 e np.float64 ao longo de uma família parametrizada de
geometrias GPS com kappa_2(G) crescente, mede:
  - erro relativo ||delta - delta_ref||_2 / ||delta_ref||_2 contra referência
    em dupla precisão (np.linalg.lstsq em float64);
  - erro de posição ||delta[:3] - delta_ref[:3]||_2 em metros;
  - verificação de kappa_2(G^T G) / kappa_2(G)^2;
  - perda de ortogonalidade ||Q^T Q - I||_2 para Householder e MGS;
  - limiares de kappa_2(G) onde cada método diverge ou falha.

Salva CSVs em results/csv/ e log completo em results/logs/experiments_B.log.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import platform
import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.geometry import (
    R_ORBITA_M,
    R_TERRA_M,
    SEED_EIXO_B,
    SIGMA_VALIDACAO_M,
    construir_matriz_g,
    gerar_constelacao_por_az_el,
)
from src.solvers import (
    erro_ortogonalidade,
    solve_normal_equations,
    solve_qr_householder,
    solve_qr_mgs,
)

RAIZ_PROJETO = Path(__file__).resolve().parent.parent
DIR_CSV = RAIZ_PROJETO / "results" / "csv"
DIR_LOGS = RAIZ_PROJETO / "results" / "logs"

DELTA_TRUE_PADRAO_M = np.array([100.0, -50.0, 200.0, 30.0], dtype=np.float64)


def _escrever_csv(caminho: Path, colunas: list[str], linhas: list[dict[str, object]]) -> None:
    """Escreve tabela em CSV UTF-8 (separador ',', ponto decimal '.', LF)."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=colunas, lineterminator="\n")
        writer.writeheader()
        writer.writerows(linhas)


def gerar_geometria_anel_perturbado(
    delta_el_deg: float,
    n_sats: int = 6,
    el_base_deg: float = 30.0,
) -> list[tuple[float, float]]:
    """Gera família de constelações GPS com kappa_2(G) controlado por delta_el_deg.

    Posiciona (n_sats - 1) satélites igualmente espaçados em azimute na elevação
    el_base_deg e 1 satélite com elevação (el_base_deg + delta_el_deg).
    Quando delta_el_deg -> 0+, a 3ª coluna de G torna-se proporcional à 4ª,
    fazendo kappa_2(G) crescer suavemente de ~3 até >1e8.
    """
    if n_sats < 4:
        raise ValueError("n_sats deve ser >= 4.")
    angulos: list[tuple[float, float]] = []
    passo_az = 360.0 / (n_sats - 1)
    for k in range(n_sats - 1):
        angulos.append((k * passo_az, el_base_deg))
    angulos.append((0.5 * passo_az, el_base_deg + delta_el_deg))
    return angulos


def _kappa2_svd(M: NDArray[np.float64]) -> float:
    """Calcula kappa_2(M) = sigma_max / sigma_min em float64 via SVD."""
    s = np.linalg.svd(M, compute_uv=False)
    if s[-1] == 0.0:
        return float("inf")
    return float(s[0] / s[-1])


def _avaliar_metodos_no_dtype(
    G64: NDArray[np.float64],
    r64: NDArray[np.float64],
    dtype: type[np.float32] | type[np.float64],
) -> dict[str, object]:
    """Avalia ne, qr_hh e qr_mgs no dtype dado contra referência lstsq em float64."""
    G_d = G64.astype(dtype)
    r_d = r64.astype(dtype)

    # Referência em dupla precisão alta para o exato sistema (G_d, r_d)
    G_ref = G_d.astype(np.float64)
    r_ref = r_d.astype(np.float64)
    kappa_g = _kappa2_svd(G_ref)
    kappa_gtg = _kappa2_svd(G_ref.T @ G_ref)

    delta_ref, _, _, _ = np.linalg.lstsq(G_ref, r_ref, rcond=None)
    norm_ref = float(np.linalg.norm(delta_ref))

    saida: dict[str, object] = {
        "kappa2_g": kappa_g,
        "kappa2_gtg": kappa_gtg,
        "norm_ref_m": norm_ref,
    }

    # (a) Equações Normais
    try:
        d_ne = solve_normal_equations(G_d, r_d)
        d_ne64 = d_ne.astype(np.float64)
        if not np.all(np.isfinite(d_ne64)):
            raise np.linalg.LinAlgError("NaN/Inf em ne")
        saida["erro_rel_ne"] = float(np.linalg.norm(d_ne64 - delta_ref) / norm_ref)
        saida["erro_pos_ne_m"] = float(np.linalg.norm(d_ne64[:3] - delta_ref[:3]))
        saida["status_ne"] = "ok"
    except np.linalg.LinAlgError:
        saida["erro_rel_ne"] = float("nan")
        saida["erro_pos_ne_m"] = float("nan")
        saida["status_ne"] = "singular"

    # (b) QR Householder
    try:
        d_hh, Q_hh = solve_qr_householder(G_d, r_d)
        d_hh64 = d_hh.astype(np.float64)
        if not np.all(np.isfinite(d_hh64)):
            raise np.linalg.LinAlgError("NaN/Inf em qr_hh")
        saida["erro_rel_qr_hh"] = float(np.linalg.norm(d_hh64 - delta_ref) / norm_ref)
        saida["erro_pos_qr_hh_m"] = float(np.linalg.norm(d_hh64[:3] - delta_ref[:3]))
        saida["ortog_hh"] = erro_ortogonalidade(Q_hh)
        saida["status_qr_hh"] = "ok"
    except np.linalg.LinAlgError:
        saida["erro_rel_qr_hh"] = float("nan")
        saida["erro_pos_qr_hh_m"] = float("nan")
        saida["ortog_hh"] = float("nan")
        saida["status_qr_hh"] = "singular"

    # (c) QR Gram–Schmidt modificado
    try:
        d_mgs, Q_mgs = solve_qr_mgs(G_d, r_d)
        d_mgs64 = d_mgs.astype(np.float64)
        if not np.all(np.isfinite(d_mgs64)):
            raise np.linalg.LinAlgError("NaN/Inf em qr_mgs")
        saida["erro_rel_qr_mgs"] = float(np.linalg.norm(d_mgs64 - delta_ref) / norm_ref)
        saida["erro_pos_qr_mgs_m"] = float(np.linalg.norm(d_mgs64[:3] - delta_ref[:3]))
        saida["ortog_mgs"] = erro_ortogonalidade(Q_mgs)
        saida["status_qr_mgs"] = "ok"
    except np.linalg.LinAlgError:
        saida["erro_rel_qr_mgs"] = float("nan")
        saida["erro_pos_qr_mgs_m"] = float("nan")
        saida["ortog_mgs"] = float("nan")
        saida["status_qr_mgs"] = "singular"

    return saida


def _primeiro_kappa_acima(
    registros: list[dict[str, float]],
    chave_kappa: str,
    chave_erro: str,
    limiar: float,
) -> float:
    """Retorna o menor kappa_2(G) onde erro_rel >= limiar (ou NaN/singular)."""
    for reg in registros:
        val = reg[chave_erro]
        if not np.isfinite(val) or val >= limiar:
            return reg[chave_kappa]
    return float("nan")


def _primeiro_kappa_descolamento(
    registros: list[dict[str, float]],
    chave_kappa: str,
    chave_erro: str,
    chave_ref_hh: str,
    fator: float = 10.0,
    piso_abs: float = 1e-6,
) -> float:
    """Retorna o menor kappa_2(G) onde erro_rel > max(fator * erro_hh, piso_abs)."""
    for reg in registros:
        val = reg[chave_erro]
        ref_hh = reg[chave_ref_hh]
        if not np.isfinite(val):
            return reg[chave_kappa]
        limite = max(fator * (ref_hh if np.isfinite(ref_hh) else 0.0), piso_abs)
        if val > limite:
            return reg[chave_kappa]
    return float("nan")


def executar_eixo_b(
    n_sats: int = 6,
    n_pontos: int = 33,
    delta_el_max_deg: float = 60.0,
    delta_el_min_deg: float = 1e-7,
    el_base_deg: float = 30.0,
    sigma_m: float = SIGMA_VALIDACAO_M,
    seed: int = SEED_EIXO_B,
    tol_div_rel: float = 1e-2,
    tol_falha_rel: float = 1.0,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Executa a varredura de condicionamento comparando NE, Householder e MGS."""
    DIR_CSV.mkdir(parents=True, exist_ok=True)
    DIR_LOGS.mkdir(parents=True, exist_ok=True)

    x_ref = np.array([0.0, 0.0, R_TERRA_M], dtype=np.float64)
    rng = np.random.default_rng(seed)
    ruido_fixo = rng.normal(loc=0.0, scale=sigma_m, size=n_sats)

    deltas_el = np.geomspace(delta_el_max_deg, delta_el_min_deg, n_pontos)

    linhas_csv: list[dict[str, object]] = []
    registros_num: list[dict[str, float]] = []

    log_linhas: list[str] = [
        f"Timestamp ISO-8601: {dt.datetime.now().isoformat(timespec='seconds')}",
        f"Python: {platform.python_version()} | NumPy: {np.__version__}",
        f"Comando: {' '.join(sys.argv)}",
        f"Parametros: n_sats={n_sats}, n_pontos={n_pontos}, "
        f"delta_el_deg=[{delta_el_max_deg}, {delta_el_min_deg}], "
        f"el_base_deg={el_base_deg}, sigma_m={sigma_m}, seed={seed}, "
        f"tol_div_rel={tol_div_rel}, tol_falha_rel={tol_falha_rel}",
        "",
        "=== Varredura Eixo B — FLOAT32 ===",
        f"{'delta_el':>10} {'kappa2(G32)':>12} {'err_ne':>11} {'err_hh':>11} "
        f"{'err_mgs':>11} {'ort_hh':>10} {'ort_mgs':>10}",
    ]

    linhas_log_f64: list[str] = [
        "",
        "=== Varredura Eixo B — FLOAT64 ===",
        f"{'delta_el':>10} {'kappa2(G64)':>12} {'k(GtG)/k^2':>11} {'err_ne':>11} "
        f"{'err_hh':>11} {'err_mgs':>11} {'ort_hh':>10} {'ort_mgs':>10}",
    ]

    for delta_el in deltas_el:
        angulos = gerar_geometria_anel_perturbado(
            delta_el_deg=float(delta_el),
            n_sats=n_sats,
            el_base_deg=el_base_deg,
        )
        satelites = gerar_constelacao_por_az_el(
            angulos, x_ref_m=x_ref, raio_orbita_m=R_ORBITA_M, ordenar=True
        )
        G64 = construir_matriz_g(satelites, x_ref, dtype=np.float64)
        r64 = G64 @ DELTA_TRUE_PADRAO_M + ruido_fixo

        res32 = _avaliar_metodos_no_dtype(G64, r64, np.float32)
        res64 = _avaliar_metodos_no_dtype(G64, r64, np.float64)

        k64 = float(res64["kappa2_g"])
        kgtg64 = float(res64["kappa2_gtg"])
        razao_k_sq = kgtg64 / (k64 * k64) if np.isfinite(k64) and k64 > 0 else float("nan")

        reg_num = {
            "delta_el_deg": float(delta_el),
            "kappa2_g_f32": float(res32["kappa2_g"]),
            "kappa2_g_f64": k64,
            "erro_rel_ne_f32": float(res32["erro_rel_ne"]),
            "erro_rel_qr_hh_f32": float(res32["erro_rel_qr_hh"]),
            "erro_rel_qr_mgs_f32": float(res32["erro_rel_qr_mgs"]),
            "ortog_hh_f32": float(res32["ortog_hh"]),
            "ortog_mgs_f32": float(res32["ortog_mgs"]),
            "erro_rel_ne_f64": float(res64["erro_rel_ne"]),
            "erro_rel_qr_hh_f64": float(res64["erro_rel_qr_hh"]),
            "erro_rel_qr_mgs_f64": float(res64["erro_rel_qr_mgs"]),
            "ortog_hh_f64": float(res64["ortog_hh"]),
            "ortog_mgs_f64": float(res64["ortog_mgs"]),
        }
        registros_num.append(reg_num)

        linhas_csv.append(
            {
                "delta_el_deg": f"{float(delta_el):.17g}",
                "n_sats": n_sats,
                "kappa2_g_f64": f"{k64:.17g}",
                "kappa2_gtg_f64": f"{kgtg64:.17g}",
                "razao_kappa_sq_f64": f"{razao_k_sq:.17g}",
                "kappa2_g_f32": f"{float(res32['kappa2_g']):.9g}",
                "erro_rel_ne_f32": f"{float(res32['erro_rel_ne']):.9g}",
                "erro_rel_qr_hh_f32": f"{float(res32['erro_rel_qr_hh']):.9g}",
                "erro_rel_qr_mgs_f32": f"{float(res32['erro_rel_qr_mgs']):.9g}",
                "erro_pos_ne_f32_m": f"{float(res32['erro_pos_ne_m']):.9g}",
                "erro_pos_qr_hh_f32_m": f"{float(res32['erro_pos_qr_hh_m']):.9g}",
                "erro_pos_qr_mgs_f32_m": f"{float(res32['erro_pos_qr_mgs_m']):.9g}",
                "ortog_hh_f32": f"{float(res32['ortog_hh']):.17g}",
                "ortog_mgs_f32": f"{float(res32['ortog_mgs']):.17g}",
                "status_ne_f32": res32["status_ne"],
                "status_qr_hh_f32": res32["status_qr_hh"],
                "status_qr_mgs_f32": res32["status_qr_mgs"],
                "erro_rel_ne_f64": f"{float(res64['erro_rel_ne']):.17g}",
                "erro_rel_qr_hh_f64": f"{float(res64['erro_rel_qr_hh']):.17g}",
                "erro_rel_qr_mgs_f64": f"{float(res64['erro_rel_qr_mgs']):.17g}",
                "erro_pos_ne_f64_m": f"{float(res64['erro_pos_ne_m']):.17g}",
                "erro_pos_qr_hh_f64_m": f"{float(res64['erro_pos_qr_hh_m']):.17g}",
                "erro_pos_qr_mgs_f64_m": f"{float(res64['erro_pos_qr_mgs_m']):.17g}",
                "ortog_hh_f64": f"{float(res64['ortog_hh']):.17g}",
                "ortog_mgs_f64": f"{float(res64['ortog_mgs']):.17g}",
                "status_ne_f64": res64["status_ne"],
                "status_qr_hh_f64": res64["status_qr_hh"],
                "status_qr_mgs_f64": res64["status_qr_mgs"],
            }
        )

        log_linhas.append(
            f"{float(delta_el):>10.2e} {float(res32['kappa2_g']):>12.3e} "
            f"{float(res32['erro_rel_ne']):>11.3e} {float(res32['erro_rel_qr_hh']):>11.3e} "
            f"{float(res32['erro_rel_qr_mgs']):>11.3e} "
            f"{float(res32['ortog_hh']):>10.2e} {float(res32['ortog_mgs']):>10.2e}"
        )
        linhas_log_f64.append(
            f"{float(delta_el):>10.2e} {k64:>12.3e} {razao_k_sq:>11.4f} "
            f"{float(res64['erro_rel_ne']):>11.3e} {float(res64['erro_rel_qr_hh']):>11.3e} "
            f"{float(res64['erro_rel_qr_mgs']):>11.3e} "
            f"{float(res64['ortog_hh']):>10.2e} {float(res64['ortog_mgs']):>10.2e}"
        )

    log_linhas.extend(linhas_log_f64)

    # Identificação dos limiares de divergência e falha
    limiares: list[dict[str, object]] = []
    for precisao, ch_k, piso_desc in (
        ("float32", "kappa2_g_f32", 1e-5),
        ("float64", "kappa2_g_f64", 1e-12),
    ):
        suf = "f32" if precisao == "float32" else "f64"
        for metodo in ("ne", "qr_hh", "qr_mgs"):
            ch_err = f"erro_rel_{metodo}_{suf}"
            k_div = _primeiro_kappa_acima(registros_num, ch_k, ch_err, tol_div_rel)
            k_falha = _primeiro_kappa_acima(registros_num, ch_k, ch_err, tol_falha_rel)
            k_desc = (
                float("nan")
                if metodo == "qr_hh"
                else _primeiro_kappa_descolamento(
                    registros_num, ch_k, ch_err, f"erro_rel_qr_hh_{suf}", fator=10.0, piso_abs=piso_desc
                )
            )
            limiares.append(
                {
                    "precisao": precisao,
                    "metodo": metodo,
                    "tol_div_rel": f"{tol_div_rel:.17g}",
                    "kappa_div_rel": f"{k_div:.17g}",
                    "tol_falha_rel": f"{tol_falha_rel:.17g}",
                    "kappa_falha_rel": f"{k_falha:.17g}",
                    "kappa_descolamento_10x_hh": f"{k_desc:.17g}",
                }
            )

    log_linhas.append("")
    log_linhas.append("=== Limiares de Divergência e Falha (kappa_2(G)) ===")
    log_linhas.append(
        f"{'Precisao':<8} {'Metodo':<8} {'k(err>=1%)':>14} {'k(err>=100%)':>14} {'k(>10x HH)':>14}"
    )
    for lim in limiares:
        log_linhas.append(
            f"{str(lim['precisao']):<8} {str(lim['metodo']):<8} "
            f"{float(lim['kappa_div_rel']):>14.3e} "
            f"{float(lim['kappa_falha_rel']):>14.3e} "
            f"{float(lim['kappa_descolamento_10x_hh']):>14.3e}"
        )

    arq_csv = DIR_CSV / "exp2_ne_vs_qr.csv"
    arq_lim = DIR_CSV / "exp2_ne_vs_qr_limiares.csv"
    arq_log = DIR_LOGS / "experiments_B.log"

    _escrever_csv(arq_csv, list(linhas_csv[0].keys()), linhas_csv)
    _escrever_csv(arq_lim, list(limiares[0].keys()), limiares)

    log_linhas.append("")
    log_linhas.append(f"CSVs gravados: {arq_csv}, {arq_lim}")
    conteudo_log = "\n".join(log_linhas) + "\n"
    arq_log.write_text(conteudo_log, encoding="utf-8")
    print(conteudo_log, end="")
    return linhas_csv, limiares


def main() -> None:
    """Ponto de entrada CLI parametrizado para o Eixo B."""
    parser = argparse.ArgumentParser(
        description="Eixo B: comparação Equações Normais vs. QR Householder vs. QR MGS."
    )
    parser.add_argument("--n-sats", type=int, default=6, help="Número de satélites (padrão: 6).")
    parser.add_argument("--n-pontos", type=int, default=33, help="Número de pontos na varredura (padrão: 33).")
    parser.add_argument("--delta-el-max", type=float, default=60.0, help="Perturbação angular máxima em graus.")
    parser.add_argument("--delta-el-min", type=float, default=1e-7, help="Perturbação angular mínima em graus.")
    parser.add_argument("--el-base", type=float, default=30.0, help="Elevação base do anel em graus.")
    parser.add_argument("--sigma", type=float, default=SIGMA_VALIDACAO_M, help="Desvio-padrão do ruído (m).")
    parser.add_argument("--seed", type=int, default=SEED_EIXO_B, help="Semente aleatória (padrão: 202).")
    parser.add_argument("--tol-div-rel", type=float, default=1e-2, help="Limiar de erro relativo para divergência.")
    parser.add_argument("--tol-falha-rel", type=float, default=1.0, help="Limiar de erro relativo para falha total.")
    args = parser.parse_args()

    executar_eixo_b(
        n_sats=args.n_sats,
        n_pontos=args.n_pontos,
        delta_el_max_deg=args.delta_el_max,
        delta_el_min_deg=args.delta_el_min,
        el_base_deg=args.el_base,
        sigma_m=args.sigma,
        seed=args.seed,
        tol_div_rel=args.tol_div_rel,
        tol_falha_rel=args.tol_falha_rel,
    )


if __name__ == "__main__":
    main()
