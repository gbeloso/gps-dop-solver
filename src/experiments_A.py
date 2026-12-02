"""Experimentos da Validação Obrigatória e do Eixo A (DOP vs. kappa_2(G)).

Responsabilidades:
- Reproduzir a tabela obrigatória (geometrias Boa e Ruim: GDOP, PDOP, HDOP, kappa_2(G)).
- Executar Monte Carlo com sigma = 5.0 m e N realizações (padrão CLI: 5000),
  calculando sqrt(tr(Cov_emp[0:3, 0:3])) e a curva do erro vs. N.
- Salvar CSVs em results/csv/ e log completo em results/logs/exp0_montecarlo.log.
- (Eixo A completo será expandido em executar_eixo_a().)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import platform
import sys
from pathlib import Path

import numpy as np

from src.dop import calcular_dop_e_condicao
from src.geometry import (
    B_REAL_PADRAO_M,
    CONSTELACAO_BOA_DEG,
    CONSTELACAO_RUIM_DEG,
    R_ORBITA_M,
    R_TERRA_M,
    SEED_VALIDACAO_MC,
    SIGMA_VALIDACAO_M,
    construir_matriz_g,
    gerar_constelacao_por_az_el,
)
from src.montecarlo import ResumoMonteCarlo, executar_montecarlo

RAIZ_PROJETO = Path(__file__).resolve().parent.parent
DIR_CSV = RAIZ_PROJETO / "results" / "csv"
DIR_LOGS = RAIZ_PROJETO / "results" / "logs"


def _escrever_csv(caminho: Path, colunas: list[str], linhas: list[dict[str, object]]) -> None:
    """Escreve tabela em CSV UTF-8 (separador ',', ponto decimal '.', LF)."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=colunas, lineterminator="\n")
        writer.writeheader()
        writer.writerows(linhas)


def executar_validacao_obrigatoria(
    n_realizacoes: int = 5_000,
    sigma_m: float = SIGMA_VALIDACAO_M,
    seed: int = SEED_VALIDACAO_MC,
) -> dict[str, ResumoMonteCarlo]:
    """Executa a tabela de validação e o Monte Carlo para Geometria Boa e Ruim."""
    DIR_CSV.mkdir(parents=True, exist_ok=True)
    DIR_LOGS.mkdir(parents=True, exist_ok=True)

    x_real = np.array([0.0, 0.0, R_TERRA_M], dtype=np.float64)
    x_inicial = np.zeros(3, dtype=np.float64)  # centro da Terra
    b_real = B_REAL_PADRAO_M

    linhas_val: list[dict[str, object]] = []
    linhas_mc: list[dict[str, object]] = []
    linhas_curva: list[dict[str, object]] = []
    resumos: dict[str, ResumoMonteCarlo] = {}

    log_linhas: list[str] = [
        f"Timestamp ISO-8601: {dt.datetime.now().isoformat(timespec='seconds')}",
        f"Python: {platform.python_version()} | NumPy: {np.__version__}",
        f"Comando: {' '.join(sys.argv)}",
        f"Parametros: N_MC={n_realizacoes}, sigma_m={sigma_m}, seed={seed}, "
        f"b_real_m={b_real}, R_TERRA_M={R_TERRA_M}, R_ORBITA_M={R_ORBITA_M}, "
        f"x_inicial_m=[0.0, 0.0, 0.0], metodo_linear='qr_hh', tol_passo_m=1e-6, max_iter=50",
        "",
    ]

    for nome, constelacao in (("boa", CONSTELACAO_BOA_DEG), ("ruim", CONSTELACAO_RUIM_DEG)):
        s = gerar_constelacao_por_az_el(constelacao, x_ref_m=x_real, raio_orbita_m=R_ORBITA_M)
        G = construir_matriz_g(s, x_real)
        m = calcular_dop_e_condicao(G)

        linhas_val.append(
            {
                "geometria": nome,
                "gdop": f"{m.gdop:.17g}",
                "pdop": f"{m.pdop:.17g}",
                "hdop": f"{m.hdop:.17g}",
                "kappa2_g": f"{m.kappa2_g:.17g}",
                "gdop_svd": f"{m.gdop_svd:.17g}",
                "diff_gdop_svd": f"{abs(m.gdop - m.gdop_svd):.17g}",
            }
        )

        resumo = executar_montecarlo(
            satelites_m=s,
            x_real_m=x_real,
            b_real_m=b_real,
            sigma_m=sigma_m,
            n_realizacoes=n_realizacoes,
            seed=seed,
            metodo_linear="qr_hh",
            x_inicial_m=x_inicial,
            b_inicial_m=0.0,
            tol_passo_m=1e-6,
            max_iter=50,
        )
        resumos[nome] = resumo

        linhas_mc.append(
            {
                "geometria": nome,
                "n_realizacoes": resumo.n_realizacoes,
                "n_convergidas": resumo.n_convergidas,
                "sigma_m": f"{resumo.sigma_m:.17g}",
                "seed": resumo.seed,
                "rmse_cov_pos_m": f"{resumo.rmse_cov_pos_m:.17g}",
                "pdop_sigma_m": f"{resumo.pdop_sigma_m:.17g}",
                "erro_relativo_pdop_pct": f"{resumo.erro_relativo_pdop_pct:.17g}",
                "rmse_direto_pos_m": f"{resumo.rmse_direto_pos_m:.17g}",
                "vies_medio_pos_m": f"{resumo.vies_medio_pos_m:.17g}",
                "rmse_cov_horiz_m": f"{resumo.rmse_cov_horiz_m:.17g}",
                "hdop_sigma_m": f"{resumo.hdop_sigma_m:.17g}",
                "erro_relativo_hdop_pct": f"{resumo.erro_relativo_hdop_pct:.17g}",
                "rmse_cov_4d_m": f"{resumo.rmse_cov_4d_m:.17g}",
                "gdop_sigma_m": f"{resumo.gdop_sigma_m:.17g}",
                "erro_relativo_gdop_pct": f"{resumo.erro_relativo_gdop_pct:.17g}",
                "media_iteracoes": f"{resumo.media_iteracoes:.17g}",
            }
        )

        for pt in resumo.curva_n:
            linhas_curva.append(
                {
                    "geometria": nome,
                    "n_amostras": pt.n_amostras,
                    "rmse_cov_pos_m": f"{pt.rmse_cov_pos_m:.17g}",
                    "rmse_direto_pos_m": f"{pt.rmse_direto_pos_m:.17g}",
                    "pdop_sigma_m": f"{pt.pdop_sigma_m:.17g}",
                    "erro_relativo_cov_pct": f"{pt.erro_relativo_cov_pct:.17g}",
                }
            )

        log_linhas.append(f"=== Monte Carlo — Geometria {nome.upper()} ===")
        log_linhas.append(
            f"Convergidas: {resumo.n_convergidas}/{resumo.n_realizacoes} "
            f"(media_iter={resumo.media_iteracoes:.3f})"
        )
        log_linhas.append(
            f"Posicao 3D (sqrt(tr(Cov_3x3))): {resumo.rmse_cov_pos_m:.6f} m | "
            f"PDOP*sigma: {resumo.pdop_sigma_m:.6f} m | "
            f"Diff rel: {resumo.erro_relativo_pdop_pct:+.4f}%"
        )
        log_linhas.append(
            f"RMSE direto 3D: {resumo.rmse_direto_pos_m:.6f} m | "
            f"Norma do vies medio: {resumo.vies_medio_pos_m:.6f} m"
        )
        log_linhas.append(
            f"Horizontal 2D (sqrt(tr(Cov_2x2))): {resumo.rmse_cov_horiz_m:.6f} m | "
            f"HDOP*sigma: {resumo.hdop_sigma_m:.6f} m | "
            f"Diff rel: {resumo.erro_relativo_hdop_pct:+.4f}%"
        )
        log_linhas.append(
            f"4D (sqrt(tr(Cov_4x4))): {resumo.rmse_cov_4d_m:.6f} m | "
            f"GDOP*sigma: {resumo.gdop_sigma_m:.6f} m | "
            f"Diff rel: {resumo.erro_relativo_gdop_pct:+.4f}%"
        )
        log_linhas.append("Curva erro vs N:")
        log_linhas.append(
            f"{'N':>6}  {'sqrt(tr Cov3x3) [m]':>20}  {'PDOP*sigma [m]':>15}  {'Diff rel (%)':>13}"
        )
        for pt in resumo.curva_n:
            log_linhas.append(
                f"{pt.n_amostras:>6d}  {pt.rmse_cov_pos_m:>20.6f}  "
                f"{pt.pdop_sigma_m:>15.6f}  {pt.erro_relativo_cov_pct:>+13.4f}"
            )
        log_linhas.append("")

    arq_val = DIR_CSV / "exp0_tabela_validacao.csv"
    arq_mc = DIR_CSV / "exp0_montecarlo_resumo.csv"
    arq_curva = DIR_CSV / "exp0_montecarlo_curva_n.csv"
    arq_log = DIR_LOGS / "exp0_montecarlo.log"

    _escrever_csv(
        arq_val,
        ["geometria", "gdop", "pdop", "hdop", "kappa2_g", "gdop_svd", "diff_gdop_svd"],
        linhas_val,
    )
    _escrever_csv(
        arq_mc,
        [
            "geometria",
            "n_realizacoes",
            "n_convergidas",
            "sigma_m",
            "seed",
            "rmse_cov_pos_m",
            "pdop_sigma_m",
            "erro_relativo_pdop_pct",
            "rmse_direto_pos_m",
            "vies_medio_pos_m",
            "rmse_cov_horiz_m",
            "hdop_sigma_m",
            "erro_relativo_hdop_pct",
            "rmse_cov_4d_m",
            "gdop_sigma_m",
            "erro_relativo_gdop_pct",
            "media_iteracoes",
        ],
        linhas_mc,
    )
    _escrever_csv(
        arq_curva,
        [
            "geometria",
            "n_amostras",
            "rmse_cov_pos_m",
            "rmse_direto_pos_m",
            "pdop_sigma_m",
            "erro_relativo_cov_pct",
        ],
        linhas_curva,
    )

    log_linhas.append(f"CSVs gravados: {arq_val}, {arq_mc}, {arq_curva}")
    conteudo_log = "\n".join(log_linhas) + "\n"
    arq_log.write_text(conteudo_log, encoding="utf-8")
    print(conteudo_log, end="")
    return resumos


def executar_eixo_a() -> None:
    """Executa os experimentos do Eixo A (DOP vs. kappa_2(G) e escala PDOP*sigma)."""
    raise NotImplementedError("Esqueleto: implementar experimentos completos do Eixo A.")


def main() -> None:
    """Ponto de entrada CLI para Validação Obrigatória (e futuramente Eixo A)."""
    parser = argparse.ArgumentParser(
        description="Validação obrigatória (tabela DOP e Monte Carlo) e Eixo A."
    )
    parser.add_argument(
        "--n-mc",
        type=int,
        default=5_000,
        help="Número de realizações de Monte Carlo (padrão: 5000).",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=SIGMA_VALIDACAO_M,
        help="Desvio-padrão do ruído em metros (padrão: 5.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED_VALIDACAO_MC,
        help="Semente do gerador default_rng (padrão: 42).",
    )
    args = parser.parse_args()
    executar_validacao_obrigatoria(
        n_realizacoes=args.n_mc,
        sigma_m=args.sigma,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
