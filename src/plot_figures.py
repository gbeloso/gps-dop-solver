"""Gera as 4 figuras principais do relatório em pdfLaTeX (PDF vetorial e PNG 300 dpi).

Lê exclusivamente os CSVs em ``results/csv/`` sem interpolar nem inventar pontos.
Executar na raiz: ``python -m src.plot_figures``.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
DIR_CSV = RAIZ / "results" / "csv"
DIR_FIGS = RAIZ / "figs"


def _ler_csv(nome: str) -> list[dict[str, str]]:
    with (DIR_CSV / nome).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _configurar_estilo() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "savefig.bbox": "tight",
    })


def _salvar(fig: plt.Figure, nome_base: str) -> None:
    DIR_FIGS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(DIR_FIGS / f"{nome_base}.pdf")
    fig.savefig(DIR_FIGS / f"{nome_base}.png", dpi=300)
    plt.close(fig)


def plotar_montecarlo_erro_vs_n() -> None:
    """(1) Erro RMSE de posição vs. N do Monte Carlo (Geometria Boa e Ruim)."""
    linhas = _ler_csv("exp0_montecarlo_curva_n.csv")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    configs = (
        ("boa", "Geometria Boa"),
        ("ruim", "Geometria Ruim"),
    )
    for ax, (geom, titulo) in zip(axs, configs):
        sub = [r for r in linhas if r["geometria"] == geom]
        ns = [int(r["n_amostras"]) for r in sub]
        rmse_dir = [float(r["rmse_direto_pos_m"]) for r in sub]
        rmse_cov = [float(r["rmse_cov_pos_m"]) for r in sub]
        pdop_sig = float(sub[0]["pdop_sigma_m"])

        ax.plot(ns, rmse_dir, "o-", linewidth=1.8, markersize=4, label=r"RMSE direto (m)")
        ax.plot(ns, rmse_cov, "s--", linewidth=1.5, markersize=3.5, label=r"RMSE covariância (m)")
        ax.axhline(pdop_sig, color="black", linestyle=":", linewidth=1.4,
                   label=rf"$\mathrm{{PDOP}}\cdot\sigma = {pdop_sig:.2f}\ \mathrm{{m}}$")
        ax.set_xscale("log")
        ax.set_title(titulo)
        ax.set_xlabel(r"Número de realizações $N$")
        ax.set_ylabel("Erro de posição RMSE (m)")
        ax.legend(loc="best", framealpha=0.92)

    fig.suptitle(r"Monte Carlo ($\sigma = 5\ \mathrm{m}$): convergência do RMSE empírico para $\mathrm{PDOP}\cdot\sigma$", y=1.02)
    _salvar(fig, "fig1_montecarlo_erro_vs_n")


def plotar_dop_kappa_vs_geometria() -> None:
    """(2) Métricas DOP (GDOP, PDOP, HDOP) e kappa_2(G) por geometria."""
    linhas = _ler_csv("exp0_tabela_validacao.csv")
    por_geom = {r["geometria"]: r for r in linhas}
    metricas = [
        ("gdop", "GDOP"),
        ("pdop", "PDOP"),
        ("hdop", "HDOP"),
        ("kappa2_g", r"$\kappa_2(G)$"),
    ]
    x = np.arange(len(metricas))
    largura = 0.36
    vals_boa = [float(por_geom["boa"][k]) for k, _ in metricas]
    vals_ruim = [float(por_geom["ruim"][k]) for k, _ in metricas]

    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    b1 = ax.bar(x - largura / 2, vals_boa, largura, label="Geometria Boa", color="#4c78a8")
    b2 = ax.bar(x + largura / 2, vals_ruim, largura, label="Geometria Ruim", color="#e45756")

    for barras in (b1, b2):
        for barra in barras:
            h = barra.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(barra.get_x() + barra.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_yscale("log")
    ax.set_ylim(0.8, max(vals_ruim) * 2.2)
    ax.set_xticks(x, [rotulo for _, rotulo in metricas])
    ax.set_ylabel("Valor adimensional (escala logarítmica)")
    ax.set_title(r"Comparação de DOP e $\kappa_2(G)$ entre Geometria Boa e Geometria Ruim")
    ax.legend(loc="upper left", framealpha=0.92)
    _salvar(fig, "fig2_dop_kappa_vs_geometria")


def plotar_ne_vs_qr_kappa() -> None:
    """(3) Erro relativo de Equações Normais vs. QR (Householder e MGS) por kappa_2(G)."""
    linhas = _ler_csv("exp2_ne_vs_qr.csv")
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)

    metodos = (
        ("ne", "Equações Normais", "o-", "#e45756"),
        ("qr_hh", "QR Householder", "s-", "#4c78a8"),
        ("qr_mgs", "QR MGS", "^--", "#54a24b"),
    )

    for ax, (prec, titulo) in zip(axs, (("f32", "Precisão simples (float32)"), ("f64", "Precisão dupla (float64)"))):
        for chave, rotulo, estilo, cor in metodos:
            xs, ys = [], []
            for r in linhas:
                if r[f"status_{chave}_{prec}"] != "ok":
                    continue
                k_val = float(r["kappa2_g_f64"])
                e_val = float(r[f"erro_rel_{chave}_{prec}"])
                if np.isfinite(k_val) and np.isfinite(e_val) and e_val > 0.0:
                    xs.append(k_val)
                    ys.append(e_val)
            ax.plot(xs, ys, estilo, color=cor, linewidth=1.6, markersize=3.8, label=rotulo)

        ax.axhline(1.0, color="gray", linestyle=":", linewidth=1.1, label="Erro relativo = 1 (100%)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(titulo)
        ax.set_xlabel(r"Número de condicionamento $\kappa_2(G)$ (adimensional)")
        ax.legend(loc="lower right", framealpha=0.92)

    axs[0].set_ylabel(r"Erro relativo $\|\Delta - \Delta_{\mathrm{ref}}\|_2 / \|\Delta_{\mathrm{ref}}\|_2$")
    fig.suptitle(r"Equações Normais vs. Fatoração QR: erro relativo em função de $\kappa_2(G)$", y=1.02)
    _salvar(fig, "fig3_ne_vs_qr_kappa")


def plotar_gauss_newton_convergencia() -> None:
    """(4) Convergência de Gauss–Newton por iteração (erro do estado em escala log)."""
    linhas = _ler_csv("exp3_convergencia_historico.csv")
    cenarios = (
        ("boa_sigma0", r"Boa, $\sigma = 0\ \mathrm{m}$", "o-", "#4c78a8"),
        ("boa_sigma5", r"Boa, $\sigma = 5\ \mathrm{m}$", "o--", "#72b7b2"),
        ("ruim_sigma0", r"Ruim, $\sigma = 0\ \mathrm{m}$", "s-", "#e45756"),
        ("ruim_sigma5", r"Ruim, $\sigma = 5\ \mathrm{m}$", "s--", "#f58518"),
        ("oito_sigma0", r"Oito satélites, $\sigma = 0\ \mathrm{m}$", "^-", "#54a24b"),
        ("oito_sigma5", r"Oito satélites, $\sigma = 5\ \mathrm{m}$", "^--", "#b279a2"),
    )

    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, (chute, titulo) in zip(axs, (("centro", "Partida no centro da Terra"), ("10km", "Partida a 10 km da solução"))):
        for prefixo, rotulo, estilo, cor in cenarios:
            nome = f"{prefixo}_{chute}"
            sub = [r for r in linhas if r["cenario"] == nome]
            ks, errs = [], []
            for r in sub:
                val = float(r["erro_estado_m"])
                if np.isfinite(val) and val > 0.0:
                    ks.append(int(r["k"]))
                    errs.append(val)
            ax.plot(ks, errs, estilo, color=cor, linewidth=1.6, markersize=4.5, label=rotulo)

        ax.set_yscale("log")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(titulo)
        ax.set_xlabel("Iteração $k$")
        ax.legend(loc="upper right", framealpha=0.92)

    axs[0].set_ylabel(r"Erro do estado à referência $\|\mathbf{z}_k - \mathbf{z}^*\|_2$ (m)")
    fig.suptitle("Gauss–Newton (QR Householder, float64): convergência por iteração", y=1.02)
    _salvar(fig, "fig4_gauss_newton_convergencia")


def main() -> None:
    _configurar_estilo()
    plotar_montecarlo_erro_vs_n()
    plotar_dop_kappa_vs_geometria()
    plotar_ne_vs_qr_kappa()
    plotar_gauss_newton_convergencia()
    print("Figuras geradas em:", DIR_FIGS)


if __name__ == "__main__":
    main()
