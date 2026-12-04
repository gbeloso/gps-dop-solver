"""Eixo C: convergência de Gauss–Newton no problema das pseudodistâncias GPS.

Executar na raiz: ``python -m src.experiments_C``. A CLI permite --seed,
--sigma, --tol-passo, --max-iter, --saida e --sem-figuras. Todos os valores
espaciais e de relógio estão em metros; os ângulos estão em graus.

C.1 compara centro da Terra e posição a 10 km, compartilhando as observações.
C.2 estima ordens locais nos sistemas determinados e sobredeterminados.
C.3 separa varreduras de tolerância e de orçamento de iterações.
C.4 investiga anéis quase coplanares, satélites quase colineares com o receptor
    e satélites exatamente repetidos.
C.5 valida candidatas algébricas e mapeia a bacia de atração (1D e 2D) da raiz
    espúria em um caso concreto com Gauss–Newton.

Posições dos satélites: sintéticas, geradas a partir de pares (azimute, elevação)
e raio orbital R_ORBITA_M = 26.560 km (sem uso nem invenção de efemérides reais).

O método experimental é o solver existente, QR Householder em float64.
SVD/lstsq são somente diagnósticos e referência local independente da resolução
linear experimental. O histórico é reconstruído: resíduos e estados referem-se
à mesma iteração, incluindo k=0. Não se altera a API do solver compartilhado.

A parada padrão ||delta|| < 1e-6 m mede o incremento, não a acurácia física.
Classificação física, resíduo, posto, condicionamento e estacionariedade são
registrados separadamente. Os CSVs conservam falhas e métricas indisponíveis
como NaN, com motivo. Um passo pequeno ou resíduo zero não identifica a raiz.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import datetime as dt
import platform
import sys
from pathlib import Path

import numpy as np

from src.experiments_B import gerar_geometria_anel_perturbado
from src.gauss_newton import resolver_gauss_newton
from src.geometry import (
    B_REAL_PADRAO_M,
    CHUTE_10KM_M,
    CONSTELACAO_BOA_DEG,
    CONSTELACAO_RUIM_DEG,
    E_MAX_ORBITA,
    R_ORBITA_M,
    R_TERRA_M,
    SEED_EIXO_C,
    SIGMA_VALIDACAO_M,
    az_el_para_versor,
    gerar_constelacao_por_az_el,
    montar_sistema_linear,
    satelite_na_orbita,
    simular_pseudodistancias,
)

RAIZ_PROJETO = Path(__file__).resolve().parent.parent
X_REAL = np.array([0.0, 0.0, R_TERRA_M, B_REAL_PADRAO_M])
ANGULOS_OITO_DEG = (
    (0.0, 80.0), (90.0, 65.0), (180.0, 70.0), (270.0, 55.0),
    (45.0, 15.0), (135.0, 25.0), (225.0, 20.0), (315.0, 30.0),
)
TOL_RAIZ_M = 1e-4
TOL_EQUIVALENCIA_M = 1e-3
TOL_ESTACIONARIEDADE_M = 1e-5  # G é adimensional: ||G.T r|| está em metros.
LIMITE_KAPPA = 1e8
PISO_ERRO_M = 1e-7
LIMITE_ALTITUDE_M = 100_000.0  # Filtro ilustrativo no modelo esférico.
NOMES_CSV = dict(resumo="convergencia_resumo", historico="convergencia_historico",
                 parada="criterio_parada", espurias="solucoes_espurias",
                 bacia="bacia_espuria", observacoes="observacoes")


def _campos_estado(estado) -> dict:
    return dict(zip(("x_m", "y_m", "z_m", "b_m"), estado))


def _agrupar_por_cenario(historico) -> dict:
    grupos = defaultdict(list)
    for linha in historico:
        grupos[linha["cenario"]].append(linha)
    return grupos


def chutes_padrao() -> dict[str, np.ndarray]:
    """Estados (x,y,z,b); a distância de 10 km refere-se só à posição."""
    return {
        "centro": np.zeros(4),
        "10km": np.array([CHUTE_10KM_M, 0.0, R_TERRA_M, 0.0]),
    }


def estimar_ordem(erros, piso_m: float = PISO_ERRO_M) -> tuple[float, str]:
    """Ordem de três erros consecutivos, atribuída ao último dos três estados.

    Usa log(e2/e1)/log(e1/e0), sem forçar valores para zeros, crescimento,
    arredondamento ou denominadores pequenos. NaN vem acompanhado de motivo.
    """
    e = np.asarray(erros, dtype=float)
    if e.shape != (3,) or not np.all(np.isfinite(e)):
        return float("nan"), "erros_invalidos"
    if np.any(e <= piso_m):
        return float("nan"), "piso_numerico"
    if not (e[2] < e[1] < e[0]):
        return float("nan"), "sem_reducao_estrita"
    logs = np.diff(np.log(e))
    if abs(logs[0]) <= 1e-8:
        return float("nan"), "denominador_pequeno"
    return float(logs[1] / logs[0]), "ok"


def diagnosticar(s, rho, estado) -> dict:
    """Métricas no mesmo estado; SVD serve para diagnóstico, não para o passo GN.

    Posto: sigma_i > max(n,4)*eps*sigma_max. O Hessiano exato de ||r||²/2 é
    G.T G - sum(r_i H_i), com H_i espacial=(I-u_i u_i.T)/distancia_i.
    """
    vazio = dict(
        residuo_norm_m=float("nan"), gradiente_norm_m=float("nan"),
        kappa2_g=float("inf"), posto_g=0,
        correcao_svd_norm_m=float("nan"), hessiano_autovalor_min=float("nan"),
    )
    if not np.all(np.isfinite(estado)):
        return vazio
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            g, r = montar_sistema_linear(s, rho, estado[:3], estado[3])
            singular = np.linalg.svd(g, compute_uv=False)
            limiar = singular[0] * max(g.shape) * np.finfo(float).eps
            correcao = np.linalg.lstsq(g, r, rcond=None)[0]
            hessiano = g.T @ g
            distancias = np.linalg.norm(s - estado[:3], axis=1)
            for linha, ri, distancia in zip(g, r, distancias):
                hessiano[:3, :3] -= ri * (np.eye(3) - np.outer(linha[:3], linha[:3])) / distancia
            return dict(
                residuo_norm_m=float(np.linalg.norm(r)),
                gradiente_norm_m=float(np.linalg.norm(g.T @ r)),
                kappa2_g=float(singular[0] / singular[-1]) if singular[-1] else float("inf"),
                posto_g=int(np.count_nonzero(singular > limiar)),
                correcao_svd_norm_m=float(np.linalg.norm(correcao)),
                hessiano_autovalor_min=float(np.linalg.eigvalsh(hessiano)[0]),
            )
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return vazio


def _iterar_referencia(s, rho, inicial) -> tuple[np.ndarray, dict]:
    """Guarda o menor gradiente, resolvendo cada sistema SVD uma única vez."""
    estado = inicial.copy()
    melhor, menor = estado.copy(), float("inf")
    for _ in range(25):
        try:
            g, r = montar_sistema_linear(s, rho, estado[:3], estado[3])
            delta, _, posto, _ = np.linalg.lstsq(g, r, rcond=None)
            gradiente = float(np.linalg.norm(g.T @ r))
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            break
        if posto < 4 or not np.isfinite(gradiente):
            break
        if gradiente < menor:
            melhor, menor = estado.copy(), gradiente
        estado = estado + delta
    return melhor, diagnosticar(s, rho, melhor)


def referencia_ruidosa(s, rho) -> tuple[np.ndarray | None, dict]:
    """Referência local float64 por SVD, verificada com dois estados iniciais.

    Seleciona o menor gradiente em 25 correções por início. Exige estabilidade
    entre inícios (<1e-4 m), posto completo, kappa<1e8, gradiente<=1e-5 m,
    correção<1e-4 m e Hessiano positivo. Não certifica mínimo global nem permite
    estimar ordem abaixo da incerteza dessa referência em dupla precisão.
    """
    finais = [_iterar_referencia(s, rho, X_REAL + deslocamento) for deslocamento in
              (np.zeros(4), np.array([100.0, -100.0, 100.0, 50.0]))]
    ref, d = min(finais, key=lambda par: par[1]["gradiente_norm_m"])
    diferenca = float(np.linalg.norm(finais[0][0] - finais[1][0]))
    confiavel = bool(
        d["posto_g"] == 4 and d["kappa2_g"] < LIMITE_KAPPA
        and diferenca < 1e-4 and d["gradiente_norm_m"] <= TOL_ESTACIONARIEDADE_M
        and d["correcao_svd_norm_m"] < 1e-4 and d["hessiano_autovalor_min"] > 0
    )
    meta = dict(
        referencia="svd_duplo_inicio" if confiavel else "referencia_inconclusiva",
        referencia_confiavel=confiavel, referencia_estabilidade_m=diferenca,
        referencia_residuo_m=d["residuo_norm_m"],
        referencia_gradiente_m=d["gradiente_norm_m"],
        referencia_piso_m=max(PISO_ERRO_M, 10 * diferenca, 10 * d["correcao_svd_norm_m"]),
    )
    return (ref if confiavel else None), meta


def candidatas_algebricas(s, rho) -> tuple[list[dict], str]:
    """Diagnóstico independente para n=4: x=a+d*b, seguido de quadrática em b.

    Escala orbital, produtos de diferenças e fórmula q/A,C/q reduzem problemas
    de cancelamento. Raízes repetidas próximas da precisão ficam inconclusivas.
    A validação usa as equações ORIGINAIS, incluindo o sinal de rho_i-b.
    """
    s, rho = np.asarray(s, dtype=float), np.asarray(rho, dtype=float)
    if (s.shape != (4, 3) or rho.shape != (4,)
            or not np.all(np.isfinite(s)) or not np.all(np.isfinite(rho))):
        return [], "entrada_invalida"
    v, q = s / R_ORBITA_M, rho / R_ORBITA_M
    matriz = 2 * (v[1:] - v[0])
    if np.linalg.matrix_rank(matriz) < 3 or np.linalg.cond(matriz) > 1e12:
        return [], "diferencas_espaciais_degeneradas"
    c = (np.sum((v[1:] - v[0]) * (v[1:] + v[0]), axis=1)
         - (q[1:] - q[0]) * (q[1:] + q[0]))
    try:
        a, d = np.linalg.solve(matriz, np.column_stack([c, 2 * (q[1:] - q[0])])).T
    except np.linalg.LinAlgError:
        return [], "diferencas_espaciais_degeneradas"
    z = a - v[0]
    aa, bb, cc = float(d @ d - 1), float(2 * (z @ d + q[0])), float(z @ z - q[0]**2)
    eps = 64 * np.finfo(float).eps * max(abs(aa), abs(bb), abs(cc), 1.0)
    status = "quadratica"
    if abs(aa) <= eps:
        if abs(bb) <= eps:
            return [], "polinomio_indeterminado" if abs(cc) <= eps else "sem_raiz"
        raizes, status = [-cc / bb], "grau_reduzido"
    else:
        disc = bb * bb - 4 * aa * cc
        margem = 64 * np.finfo(float).eps * max(bb * bb + abs(4 * aa * cc), 1.0)
        if disc < -margem:
            return [], "sem_raizes_reais"
        if disc <= margem:
            raizes, status = [-bb / (2 * aa)], "raiz_repetida_ou_inconclusiva"
        else:
            aux = -0.5 * (bb + np.copysign(np.sqrt(disc), bb))
            raizes = [aux / aa, cc / aux]
    linhas = []
    for beta in sorted(raizes):
        estado = np.r_[(a + d * beta) * R_ORBITA_M, beta * R_ORBITA_M]
        r = rho - (np.linalg.norm(s - estado[:3], axis=1) + estado[3])
        res = float(np.linalg.norm(r))
        sinal = bool(np.all(rho - estado[3] >= 0.0))
        valida = bool(sinal and res <= TOL_RAIZ_M and status != "raiz_repetida_ou_inconclusiva")
        raio = float(np.linalg.norm(estado[:3]))
        linhas.append(dict(
            **_campos_estado(estado),
            residuo_norm_m=res, sinal_distancias_valido=sinal, candidata_valida=valida,
            erro_pos_m=float(np.linalg.norm(estado[:3] - X_REAL[:3])),
            raio_pos_m=raio, altitude_radial_m=raio - R_TERRA_M,
            fora_orbita=bool(raio > R_ORBITA_M),
            diagnostico_candidata="validada_original" if valida else "rejeitada_ou_inconclusiva",
        ))
    return linhas, status


def executar_cenario(s, rho, inicial, *, cenario: str, geometria: str, estudo: str,
                     chute: str, sigma_m: float, seed: int, tol_passo_m: float = 1e-6,
                     max_iter: int = 50, referencia=None, meta_referencia=None) -> tuple[dict, list[dict]]:
    """Executa GN, alinha seu histórico e separa parada de classificação física.

    Sem referência verificada, a ordem fica indisponível. kappa>=1e8 impede
    chamar um resíduo pequeno afastado da verdade de raiz alternativa confiável.
    As falhas esperadas são dados, não razão para interromper os outros casos.
    """
    inicial = np.asarray(inicial, dtype=float)
    detalhe = ""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        try:
            resultado = resolver_gauss_newton(
                s, rho, inicial[:3], inicial[3], metodo_linear="qr_hh",
                dtype=np.float64, tol_passo_m=tol_passo_m, max_iter=max_iter,
            )
            final = np.r_[resultado.x_m, resultado.b_m]
            convergiu, motivo, it = resultado.convergiu, resultado.motivo_parada, resultado.iteracoes
            estados = [(0, inicial.copy(), float("nan"))] + [
                (h.iteracao, np.r_[h.x_m, h.b_m], h.delta_norm_m) for h in resultado.historico
            ]
        except (np.linalg.LinAlgError, ValueError, FloatingPointError) as exc:
            # Não há histórico recuperável se uma exceção escapar do solver.
            final, convergiu, motivo, it = inicial.copy(), False, "excecao_experimental", 0
            detalhe = f"{type(exc).__name__}: {exc}"
            estados = [(0, final.copy(), float("nan"))]
    diagnosticos = [diagnosticar(s, rho, estado) for _, estado, _ in estados]
    diag_inicial, diag = diagnosticos[0], diagnosticos[-1]
    erro_pos = float(np.linalg.norm(final[:3] - X_REAL[:3]))
    erro_real = float(np.linalg.norm(final - X_REAL))
    raio = float(np.linalg.norm(final[:3]))
    sinal = bool(np.all(np.isfinite(final)) and np.all(rho - final[3] >= 0.0))
    estacionario = bool(diag["gradiente_norm_m"] <= TOL_ESTACIONARIEDADE_M)
    raiz = bool(sinal and diag["residuo_norm_m"] <= TOL_RAIZ_M)
    if diag["posto_g"] < 4:
        classe = "geometria_degenerada"
    elif not convergiu:
        classe = "nao_convergencia"
    elif raiz and sigma_m == 0 and erro_real <= TOL_EQUIVALENCIA_M:
        classe = "raiz_verdadeira"
    elif diag["kappa2_g"] >= LIMITE_KAPPA:
        classe = "inconclusivo"
    elif raiz and sigma_m == 0:
        classe = "raiz_alternativa_valida"
    elif raiz:
        classe = "raiz_dados_ruidosos"
    elif (estacionario and diag["correcao_svd_norm_m"] < TOL_EQUIVALENCIA_M
          and diag["hessiano_autovalor_min"] > 0):
        classe = "minimo_nao_nulo"
    else:
        classe = "inconclusivo"
    meta = dict(meta_referencia or {})
    if (referencia is None and sigma_m == 0 and raiz and diag["posto_g"] == 4
            and erro_real <= TOL_EQUIVALENCIA_M):
        referencia = X_REAL
        meta = dict(referencia="verdade_simulada", referencia_confiavel=True,
                    referencia_piso_m=PISO_ERRO_M)
    if referencia is not None and (diag["posto_g"] < 4 or np.linalg.norm(final - referencia) > TOL_EQUIVALENCIA_M):
        referencia = None
        meta["referencia"] = "trajetoria_fora_da_referencia"
        meta["referencia_confiavel"] = False
    meta.setdefault("referencia", "indisponivel")
    meta.setdefault("referencia_confiavel", False)
    # Piso conservador de arredondamento dos dados amplificado pela geometria.
    piso = max(meta.get("referencia_piso_m", PISO_ERRO_M),
               8 * np.finfo(float).eps * max(float(np.max(np.abs(rho))), 1.0) * diag["kappa2_g"])
    if referencia is not None:
        meta["referencia_piso_m"] = piso
    historico, erros = [], []
    for (k, estado, passo), diagnostico in zip(estados, diagnosticos):
        e = float(np.linalg.norm(estado - referencia)) if referencia is not None else float("nan")
        erros.append(e)
        p, razao = (estimar_ordem(erros[-3:], piso) if len(erros) >= 3
                    else (float("nan"), "menos_de_tres_estados"))
        if referencia is None:
            razao = "referencia_indisponivel"
        historico.append(dict(
            cenario=cenario, k=k, **_campos_estado(estado),
            passo_norm_m=passo, erro_pos_m=float(np.linalg.norm(estado[:3] - X_REAL[:3])),
            erro_relogio_m=abs(float(estado[3] - X_REAL[3])), erro_estado_m=e,
            ordem_empirica=p, motivo_ordem=razao, **diagnostico,
        ))
    passos = [h["passo_norm_m"] for h in historico[-3:] if np.isfinite(h["passo_norm_m"])]
    estagnou = bool(len(passos) == 3 and min(passos) > 0
                    and max(passos) / min(passos) < 2 and not convergiu)
    resumo = dict(
        cenario=cenario, estudo=estudo, geometria=geometria, n_sats=len(s), sigma_m=sigma_m,
        seed=seed, chute=chute, metodo="qr_hh", dtype="float64", tol_passo_m=tol_passo_m,
        max_iter=max_iter, x_inicial_m=inicial[0], y_inicial_m=inicial[1],
        z_inicial_m=inicial[2], b_inicial_m=inicial[3], iteracoes=it,
        estados_registrados=len(estados), convergiu=convergiu, motivo_parada=motivo,
        **_campos_estado(final), erro_pos_m=erro_pos,
        erro_relogio_m=abs(float(final[3] - X_REAL[3])), erro_estado_m=erros[-1],
        passo_norm_m=historico[-1]["passo_norm_m"], **diag,
        kappa2_g_inicial=diag_inicial["kappa2_g"], posto_g_inicial=diag_inicial["posto_g"],
        classificacao=classe, estacionario=estacionario, estagnacao=estagnou,
        passo_pequeno_sem_estacionariedade=bool(convergiu and not estacionario),
        sinal_distancias_valido=sinal, raio_pos_m=raio, altitude_radial_m=raio - R_TERRA_M,
        plausivel_esferico=bool(abs(raio - R_TERRA_M) <= LIMITE_ALTITUDE_M),
        fora_orbita=bool(raio > R_ORBITA_M), detalhe_falha=detalhe, **meta,
    )
    return resumo, historico


def _escrever_csv(caminho: Path, linhas: list[dict]) -> None:
    """UTF-8, vírgula, LF, floats completos; união de colunas para tipos distintos."""
    colunas = list(dict.fromkeys(c for linha in linhas for c in linha))
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("w", encoding="utf-8", newline="") as arquivo:
        writer = csv.DictWriter(arquivo, fieldnames=colunas, lineterminator="\n")
        writer.writeheader()
        writer.writerows(linhas)


def _salvar_figura(fig, pasta: Path, nome: str) -> None:
    import matplotlib.pyplot as plt

    fig.tight_layout()
    fig.savefig(pasta / f"exp3_{nome}.png", dpi=150)
    plt.close(fig)


def _gerar_figuras(raiz: Path, resumo: list[dict], historico: list[dict],
                   parada: list[dict], bacia: list[dict] | None = None,
                   selecionada=None) -> None:
    """Figuras PNG sem interface gráfica; zeros/NaN são omitidos na escala log."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    pasta = raiz / "figs"
    pasta.mkdir(parents=True, exist_ok=True)
    por_cenario = _agrupar_por_cenario(historico)
    for campo, nome, ylabel, log in (
        ("erro_estado_m", "erro", "Erro do estado à referência (m)", True),
        ("ordem_empirica", "ordem", "Ordem empírica (três estados)", False),
    ):
        fig, ax = plt.subplots(figsize=(10, 6))
        for r in resumo:
            if r["estudo"] != "C1_C2" or r["chute"] != "centro" or r["geometria"] == "ruim":
                continue
            h = por_cenario[r["cenario"]]
            ys = [v[campo] if np.isfinite(v[campo]) and (not log or v[campo] > 0) else np.nan for v in h]
            ax.plot([v["k"] for v in h], ys, "o-", label=f"{r['geometria']}, sigma={r['sigma_m']:g} m")
        if log:
            ax.set_yscale("log")
        else:
            ax.axhline(2, color="gray", linestyle="--", label="p = 2")
        ax.set(xlabel="Iteração k", ylabel=ylabel,
               title="Eixo C — centro da Terra; lacunas indicam dados inválidos")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend()
        ax.grid(True, alpha=0.25)
        _salvar_figura(fig, pasta, nome)
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for sigma in sorted({r["sigma_m"] for r in parada}):
        rows = [r for r in parada if r["sigma_m"] == sigma and r["tipo_varredura"] == "tolerancia"]
        xs = [r["tol_passo_m"] for r in rows]
        axs[0].plot(xs, [r["iteracoes"] for r in rows], "o-", label=f"sigma={sigma:g} m")
        axs[1].plot(xs, [r["erro_pos_m"] if r["erro_pos_m"] > 0 else np.nan for r in rows], "o-")
    for ax in axs:
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xlabel("Tolerância do passo (m)")
        ax.grid(True, alpha=0.25)
    axs[0].set_ylabel("Iterações (inclui término em max_iter)")
    axs[0].legend()
    axs[1].set_ylabel("Erro físico de posição (m)")
    axs[1].set_yscale("log")
    _salvar_figura(fig, pasta, "parada")
    fig, ax = plt.subplots(figsize=(10, 5))
    rows = [r for r in resumo if r["estudo"] == "C1_C2"]
    ax.bar(range(len(rows)), [r["iteracoes"] for r in rows])
    ax.set_xticks(range(len(rows)), [f"{r['geometria']}\n{r['chute']}\ns={r['sigma_m']:g}" for r in rows],
                  rotation=45, ha="right")
    ax.set_ylabel("Iterações")
    _salvar_figura(fig, pasta, "iteracoes")
    if bacia and selecionada is not None:
        _gerar_figura_bacia(pasta, bacia, selecionada)


def _gerar_figura_bacia(pasta: Path, bacia: list[dict], selecionada) -> None:
    """Mapa 2D da bacia de atração (raiz verdadeira vs. espúria vs. falha) em b_0 = 0."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    pontos_2d = [r for r in bacia if r["tipo_malha"] == "grade_2d"]
    if not pontos_2d:
        return
    geom, s, _, candidatas = selecionada
    c_esp = next(
        (c for c in candidatas if c["candidata_valida"] and c["erro_pos_m"] > TOL_EQUIVALENCIA_M),
        None,
    )
    if c_esp is None:
        return
    x_esp = np.array([c_esp["x_m"], c_esp["y_m"], c_esp["z_m"]])
    xy_esp = np.array([x_esp[0], x_esp[1], 0.0])
    e_lat = xy_esp / np.linalg.norm(xy_esp)

    us = sorted({r["u_lat_km"] for r in pontos_2d})
    zs = sorted({r["z_inicial_km"] for r in pontos_2d})
    mapa_cod = {"raiz_verdadeira": 0, "raiz_espuria": 1, "nao_convergencia": 2}
    idx_u = {val: i for i, val in enumerate(us)}
    idx_z = {val: i for i, val in enumerate(zs)}
    grade = np.full((len(zs), len(us)), 2, dtype=int)
    for r in pontos_2d:
        grade[idx_z[r["z_inicial_km"]], idx_u[r["u_lat_km"]]] = mapa_cod.get(r["destino"], 2)

    fig, ax = plt.subplots(figsize=(8.5, 7.0))
    cmap = ListedColormap(["#4c78a8", "#e45756", "#d9d9d9"])
    ax.pcolormesh(us, zs, grade, cmap=cmap, vmin=0, vmax=2, shading="nearest")

    # Círculos de referência: superfície terrestre e órbita nominal
    ang = np.linspace(0.0, 2.0 * np.pi, 360)
    ax.plot((R_TERRA_M / 1e3) * np.cos(ang), (R_TERRA_M / 1e3) * np.sin(ang),
            "k--", linewidth=1.0, label="Superfície da Terra (6.371 km)")
    ax.plot((R_ORBITA_M / 1e3) * np.cos(ang), (R_ORBITA_M / 1e3) * np.sin(ang),
            "k:", linewidth=1.0, label="Órbita nominal (26.560 km)")

    # Projeção dos satélites, raiz verdadeira e raiz espúria no plano (e_lat, e_z)
    sat_u = [float(np.dot(si, e_lat)) / 1e3 for si in s]
    sat_z = [float(si[2]) / 1e3 for si in s]
    ax.scatter(sat_u, sat_z, marker="^", s=70, color="#2ca02c", edgecolor="black",
               zorder=5, label="Satélites (projeção)")
    ax.scatter([0.0], [R_TERRA_M / 1e3], marker="*", s=160, color="white", edgecolor="black",
               zorder=6, label="Raiz verdadeira")
    ax.scatter([float(np.dot(x_esp, e_lat)) / 1e3], [x_esp[2] / 1e3], marker="X", s=110,
               color="yellow", edgecolor="black", zorder=6, label="Raiz espúria")

    handles, labels = ax.get_legend_handles_labels()
    regioes = [
        Patch(facecolor="#4c78a8", label="Converge à raiz verdadeira"),
        Patch(facecolor="#e45756", label="Converge à raiz espúria"),
        Patch(facecolor="#d9d9d9", label="Não converge / diverge"),
    ]
    ax.legend(handles=regioes + handles, loc="lower left", fontsize=8.5, framealpha=0.92)
    ax.set(
        xlabel="Coordenada lateral no plano da raiz espúria u_lat (km)",
        ylabel="Coordenada vertical z (km)",
        title=f"Eixo C.5 — Bacia de atração ({geom}, b_0 = 0 m)",
        xlim=(min(us), max(us)),
        ylim=(min(zs), max(zs)),
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    _salvar_figura(fig, pasta, "bacia_espuria")


def _validar_parametros(seed, sigma_m, tol_passo_m, max_iter) -> None:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed deve ser inteiro não negativo")
    if not np.isfinite(sigma_m) or sigma_m < 0:
        raise ValueError("sigma deve ser finito e não negativo")
    if not np.isfinite(tol_passo_m) or tol_passo_m <= 0:
        raise ValueError("tol-passo deve ser finita e positiva")
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max-iter deve ser inteiro positivo")


def _registrar_observacoes(tabelas, nome, s, rho, sigma, seed) -> None:
    tabelas["observacoes"].extend(
        dict(dados=nome, satelite=i, sx_m=sat[0], sy_m=sat[1], sz_m=sat[2],
             rho_m=medida, sigma_m=sigma, seed=seed)
        for i, (sat, medida) in enumerate(zip(s, rho))
    )


def _registrar_cenario(tabelas, s, rho, inicial, *, dados, **opcoes) -> dict:
    resumo, historico = executar_cenario(s, rho, inicial, **opcoes)
    resumo["dados"] = dados
    tabelas["resumo"].append(resumo)
    tabelas["historico"].extend(historico)
    return resumo


def _executar_chutes(tabelas, s, rho, chutes, prefixo, **opcoes) -> list[dict]:
    return [_registrar_cenario(tabelas, s, rho, inicial, cenario=f"{prefixo}_{chute}",
                              chute=chute, **opcoes) for chute, inicial in chutes.items()]


def _varrer_parada(tabelas, s, rho, **opcoes) -> None:
    for tipo, valores in (("tolerancia", (1e-2, 1e-4, 1e-6, 1e-8, 1e-10)),
                           ("max_iter", (5, 10, 25, 50))):
        for valor in valores:
            parametros = {**opcoes, "estudo": "C3",
                          "tol_passo_m" if tipo == "tolerancia" else "max_iter": valor}
            r = _registrar_cenario(tabelas, s, rho, chutes_padrao()["centro"], chute="centro",
                                  cenario=f"parada_{opcoes['dados']}_{tipo}_{valor:g}", **parametros)
            r["tipo_varredura"] = tipo
            tabelas["parada"].append(r)


def gerar_geometria_quase_colinear(delta_deg: float) -> np.ndarray:
    """Gera 4 satélites distintos quase colineares com o receptor no zênite.

    Usa elevações distintas dentro de um cone de abertura ``delta_deg`` em torno
    do zênite e raios orbitais distintos em +/-1,5% de R_ORBITA_M (dentro de
    E_MAX_ORBITA), evitando coincidir com o caso de anel de elevação constante
    ou com satélites idênticos.
    """
    azimutes = (0.0, 90.0, 180.0, 270.0)
    fatores_el = (1.0, 0.8, 0.6, 0.4)
    fatores_raio = (0.985, 0.995, 1.005, 1.015)
    return np.vstack([
        satelite_na_orbita(
            X_REAL[:3],
            az_el_para_versor(az, 90.0 - f_el * delta_deg),
            raio_orbita_m=R_ORBITA_M * f_r,
        )
        for az, f_el, f_r in zip(azimutes, fatores_el, fatores_raio)
    ])


def _geometrias_estudos() -> tuple:
    principais = [(nome, gerar_constelacao_por_az_el(angulos)) for nome, angulos in
                  (("boa", CONSTELACAO_BOA_DEG), ("ruim", CONSTELACAO_RUIM_DEG), ("oito", ANGULOS_OITO_DEG))]
    degeneradas = [(f"anel_{delta:g}", gerar_constelacao_por_az_el(gerar_geometria_anel_perturbado(delta)))
                   for delta in (1.0, 1e-3, 1e-6, 1e-9)]
    degeneradas.append(("repetidos", np.repeat(principais[0][1][:1], 4, axis=0)))
    # Satélites distintos quase colineares com o receptor (após os cenários base para preservar a sequência do RNG)
    for delta in (1.0, 1e-2, 1e-4):
        degeneradas.append((f"colinear_{delta:g}", gerar_geometria_quase_colinear(delta)))
    return ("C1_C2", principais), ("C4", degeneradas)


def _executar_geometrias(tabelas, geometrias, sigmas, rng, estudo, **parametros) -> None:
    """C.1/C.2 e C.4 compartilham a preparação e o registro de cada conjunto de medidas."""
    for geom, s in geometrias:
        ruido = rng.normal(0.0, 1.0, len(s))
        for sigma in sigmas:
            rho = simular_pseudodistancias(s, X_REAL[:3], X_REAL[3], ruido * sigma)
            dados = f"{geom}_sigma{sigma:g}"
            _registrar_observacoes(tabelas, dados, s, rho, sigma, parametros["seed"])
            ref, meta = referencia_ruidosa(s, rho) if estudo == "C1_C2" and sigma else (None, None)
            opcoes = dict(dados=dados, geometria=geom, estudo=estudo, sigma_m=sigma,
                          referencia=ref, meta_referencia=meta, **parametros)
            _executar_chutes(tabelas, s, rho, chutes_padrao(), dados, **opcoes)
            if estudo == "C1_C2" and geom == "oito":
                _varrer_parada(tabelas, s, rho, **opcoes)


def _geometrias_busca(seed):
    """Duas oficiais e 64 geometrias; RNG separado mantém a busca independente do ruído."""
    rng = np.random.default_rng(seed)
    busca = [("boa", gerar_constelacao_por_az_el(CONSTELACAO_BOA_DEG)),
             ("ruim", gerar_constelacao_por_az_el(CONSTELACAO_RUIM_DEG))]
    for j in range(64):
        angulos = zip(rng.uniform(0.0, 360.0, 4), rng.uniform(60.0, 85.0, 4))
        s = np.vstack([satelite_na_orbita(X_REAL[:3], az_el_para_versor(az, el),
                       R_ORBITA_M * (1 + rng.uniform(-E_MAX_ORBITA, E_MAX_ORBITA))) for az, el in angulos])
        busca.append((f"busca_{j:02d}", s))
    return busca


def _chutes_espurios(candidatas) -> dict:
    chutes = chutes_padrao() | {
        "norte_distante": np.array([0.0, 0.0, 2 * R_ORBITA_M, 0.0]),
        "sul_distante": np.array([0.0, 0.0, -2 * R_ORBITA_M, 0.0]),
        "lateral_distante": np.array([2 * R_ORBITA_M, 0.0, 0.0, 0.0]),
    }
    for j, c in enumerate(candidatas):
        if c["candidata_valida"]:
            chutes[f"perto_candidata_{j}"] = (np.array([c[k] for k in ("x_m", "y_m", "z_m", "b_m")])
                                             + np.array([1000.0, -1000.0, 1000.0, 100.0]))
    return chutes


def _classificar_destino_bacia(s, rho, x0_m: np.ndarray, b0_m: float, x_esp: np.ndarray,
                                tol_passo_m: float, max_iter: int) -> tuple[str, int, str]:
    """Executa GN a partir de (x0_m, b0_m) e classifica o destino frente às duas raízes."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        try:
            res = resolver_gauss_newton(
                s, rho, x0_m, b0_m, metodo_linear="qr_hh",
                dtype=np.float64, tol_passo_m=tol_passo_m, max_iter=max_iter,
            )
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return "nao_convergencia", 0, "excecao_experimental"
    if not res.convergiu:
        return "nao_convergencia", res.iteracoes, res.motivo_parada
    final = np.r_[res.x_m, res.b_m]
    if np.linalg.norm(final - X_REAL) <= TOL_EQUIVALENCIA_M:
        return "raiz_verdadeira", res.iteracoes, res.motivo_parada
    if np.linalg.norm(final - x_esp) <= TOL_EQUIVALENCIA_M:
        return "raiz_espuria", res.iteracoes, res.motivo_parada
    return "nao_convergencia", res.iteracoes, "outra_solucao"


def _mapear_bacia_espuria(tabelas, selecionada, *, tol_passo_m: float, max_iter: int) -> None:
    """Mapeia a região de partida (1D e 2D, com b_0 = 0) que converge à raiz espúria.

    1D: varredura ao longo da reta x(t) = (1 - t) x_real + t x_esp, t in [-0.2, 1.4].
    2D: grade 31x31 no plano gerado pelo eixo vertical e_z e pela projeção horizontal
        de x_esp (e_lat), cobrindo u_lat in [-25.000, 25.000] km e z in [-10.000, 45.000] km.
    """
    if selecionada is None:
        return
    geom, s, rho, candidatas = selecionada
    c_esp = next(
        (c for c in candidatas if c["candidata_valida"] and c["erro_pos_m"] > TOL_EQUIVALENCIA_M),
        None,
    )
    if c_esp is None:
        return
    x_esp = np.array([c_esp["x_m"], c_esp["y_m"], c_esp["z_m"], c_esp["b_m"]])
    xy_esp = np.array([x_esp[0], x_esp[1], 0.0])
    norm_xy = float(np.linalg.norm(xy_esp))
    e_lat = xy_esp / norm_xy if norm_xy > 0.0 else np.array([1.0, 0.0, 0.0])
    e_z = np.array([0.0, 0.0, 1.0])

    # Varredura 1D na reta entre a raiz verdadeira e a raiz espúria (b_0 = 0)
    for t in np.linspace(-0.2, 1.4, 17):
        x0 = (1.0 - t) * X_REAL[:3] + t * x_esp[:3]
        destino, it, motivo = _classificar_destino_bacia(
            s, rho, x0, 0.0, x_esp, tol_passo_m, max_iter
        )
        tabelas["bacia"].append(dict(
            geometria=geom, tipo_malha="reta_1d", parametro_t=float(t),
            u_lat_km=float(np.dot(x0, e_lat)) / 1e3, z_inicial_km=float(x0[2]) / 1e3,
            x_inicial_m=float(x0[0]), y_inicial_m=float(x0[1]), z_inicial_m=float(x0[2]),
            b_inicial_m=0.0, raio_inicial_km=float(np.linalg.norm(x0)) / 1e3,
            destino=destino, iteracoes=it, motivo_parada=motivo,
        ))

    # Grade 2D no plano (e_lat, e_z) com b_0 = 0
    for z_km in np.linspace(-10_000.0, 45_000.0, 31):
        for u_km in np.linspace(-25_000.0, 25_000.0, 31):
            x0 = (u_km * 1e3) * e_lat + (z_km * 1e3) * e_z
            destino, it, motivo = _classificar_destino_bacia(
                s, rho, x0, 0.0, x_esp, tol_passo_m, max_iter
            )
            tabelas["bacia"].append(dict(
                geometria=geom, tipo_malha="grade_2d", parametro_t=float("nan"),
                u_lat_km=float(u_km), z_inicial_km=float(z_km),
                x_inicial_m=float(x0[0]), y_inicial_m=float(x0[1]), z_inicial_m=float(x0[2]),
                b_inicial_m=0.0, raio_inicial_km=float(np.linalg.norm(x0)) / 1e3,
                destino=destino, iteracoes=it, motivo_parada=motivo,
            ))


def _investigar_espurias(tabelas, **parametros):
    """Valida todas as candidatas; reutiliza as medidas e raízes ao executar GN."""
    casos, selecionada, prioridade = [], None, -1
    for i, (geom, s) in enumerate(_geometrias_busca(parametros["seed"])):
        rho = simular_pseudodistancias(s, X_REAL[:3], X_REAL[3])
        dados = f"espuria_{geom}"
        _registrar_observacoes(tabelas, dados, s, rho, 0.0, parametros["seed"])
        candidatas, status = candidatas_algebricas(s, rho)
        caso = geom, s, rho, candidatas
        if i < 2:
            casos.append(caso)
        if not candidatas:
            tabelas["espurias"].append(dict(tipo="diagnostico", geometria=geom, dados=dados,
                                           status_algebra=status, candidata_valida=False))
        for j, c in enumerate(candidatas):
            tabelas["espurias"].append(dict(tipo="candidata", geometria=geom, dados=dados,
                                           candidata=j, status_algebra=status, **c))
            if c["candidata_valida"] and c["erro_pos_m"] > TOL_EQUIVALENCIA_M:
                p = int(c["fora_orbita"])
                if p > prioridade:
                    selecionada, prioridade = caso, p
    for geom, s, rho, candidatas in casos + ([selecionada] if selecionada else []):
        dados = f"espuria_{geom}"
        resultados = _executar_chutes(tabelas, s, rho, _chutes_espurios(candidatas), dados,
                                     dados=dados, geometria=geom, estudo="C5", sigma_m=0.0, **parametros)
        tabelas["espurias"].extend(dict(tipo="gauss_newton", **r) for r in resultados)
    _mapear_bacia_espuria(
        tabelas, selecionada,
        tol_passo_m=parametros["tol_passo_m"], max_iter=parametros["max_iter"],
    )
    return selecionada


def _escrever_log(raiz, tabelas, selecionada, gerar_figuras, *, seed, sigma_m, tol_passo_m, max_iter) -> None:
    resumos, historicos = tabelas["resumo"], tabelas["historico"]
    por_cenario = _agrupar_por_cenario(historicos)
    classes = dict(sorted(Counter(r["classificacao"] for r in resumos).items()))
    log = [
        f"Timestamp UTC: {dt.datetime.now(dt.timezone.utc).isoformat()}",
        f"Python: {platform.python_version()} | NumPy: {np.__version__}",
        f"Comando: {' '.join(sys.argv)}",
        f"seed={seed}, sigma_m={sigma_m}, tol_passo_m={tol_passo_m}, max_iter={max_iter}, qr_hh/float64",
        f"Tolerancias: raiz={TOL_RAIZ_M} m, equivalencia={TOL_EQUIVALENCIA_M} m, "
        f"gradiente={TOL_ESTACIONARIEDADE_M} m, piso={PISO_ERRO_M} m, altitude={LIMITE_ALTITUDE_M} m",
        "Referencia ruidosa: SVD float64, 25 correcoes, dois inicios; ver metadados nos CSVs.",
        "Posicoes de satelites: sinteticas, geradas por (azimute, elevacao) e raio orbital 26560 km (sem efemerides reais).",
        "Busca espuria: 2 oficiais + 64 constelacoes; elevacao 60..85 graus, raios +/-2%.",
        f"Geometria alternativa selecionada: {selecionada[0] if selecionada else 'nenhuma'}",
        f"Cenarios: {len(resumos)} | Estados: {len(historicos)} | Classificacoes: {classes}",
        "Historico: k=0 inicial; cada residuo foi recalculado no estado da mesma linha.",
        "Ordem na linha k: erros de k-2,k-1,k. NaN e motivo indicam estimativa indisponivel.",
        "Poucas ordens uteis nao provam uma taxa assintotica; nao calcular media do transiente.",
    ]
    for r in resumos:
        log.append(
            f"{r['cenario']}: it={r['iteracoes']}, {r['motivo_parada']}, {r['classificacao']}, "
            f"erro_pos={r['erro_pos_m']:.9g} m, residuo={r['residuo_norm_m']:.9g} m, "
            f"posto={r['posto_g']}, kappa={r['kappa2_g']:.6g}, "
            f"gradiente={r['gradiente_norm_m']:.6g}, detalhe={r['detalhe_falha']}"
        )
    conclusoes = ["Conclusoes medidas:"]
    for r in resumos:
        if r["estudo"] == "C1_C2":
            conclusoes.append(
                f"C1 {r['geometria']} sigma={r['sigma_m']:g} {r['chute']}: "
                f"{r['iteracoes']} iteracoes, {r['classificacao']}"
            )
            if r["chute"] == "centro":
                ordens = [h["ordem_empirica"] for h in por_cenario[r["cenario"]] if h["motivo_ordem"] == "ok"]
                log.append(f"C2 {r['cenario']}: ordens locais validas={ordens}; referencia={r['referencia']}")
    alternativas = [r for r in resumos if r["estudo"] == "C5" and r["classificacao"] == "raiz_alternativa_valida"]
    conclusoes.append(f"C5: {len(alternativas)} convergencias a outra raiz valida.")
    for r in alternativas:
        log.append(f"C5 {r['cenario']}: raio={r['raio_pos_m']:.9g} m, fora_orbita={r['fora_orbita']}")
    bacia = tabelas["bacia"]
    if bacia:
        reta = [b for b in bacia if b["tipo_malha"] == "reta_1d"]
        grade = [b for b in bacia if b["tipo_malha"] == "grade_2d"]
        cont_reta = dict(sorted(Counter(b["destino"] for b in reta).items()))
        cont_grade = dict(sorted(Counter(b["destino"] for b in grade).items()))
        t_esp = [b["parametro_t"] for b in reta if b["destino"] == "raiz_espuria"]
        r_esp_2d = [b["raio_inicial_km"] for b in grade if b["destino"] == "raiz_espuria"]
        z_esp_2d = [b["z_inicial_km"] for b in grade if b["destino"] == "raiz_espuria"]
        log.append(
            f"C5 bacia 1D (b0=0, {len(reta)} pts): {cont_reta}; "
            f"t_espuria={[round(v, 3) for v in t_esp]}"
        )
        if r_esp_2d:
            log.append(
                f"C5 bacia 2D (b0=0, {len(grade)} pts): {cont_grade}; "
                f"regiao espuria: raio_inicial=[{min(r_esp_2d):.1f}, {max(r_esp_2d):.1f}] km, "
                f"z_inicial=[{min(z_esp_2d):.1f}, {max(z_esp_2d):.1f}] km"
            )
        else:
            log.append(f"C5 bacia 2D (b0=0, {len(grade)} pts): {cont_grade}")
        conclusoes.append(
            f"C5 bacia 2D (b0=0): {cont_grade.get('raiz_verdadeira', 0)} real, "
            f"{cont_grade.get('raiz_espuria', 0)} espuria, "
            f"{cont_grade.get('nao_convergencia', 0)} falha em {len(grade)} pontos."
        )
    log.extend([
        "C3: 1e-6 m limita o incremento, nao o erro fisico; ver custo/erro/residuo na varredura.",
        "C3: apertar a tolerancia pode causar estagnacao por arredondamento; max_iter limita o custo.",
        "C4: verificar posto e kappa mesmo com residuo zero e parada por passo pequeno.",
        "C5: ausencia de candidata valida na busca limitada nao prova unicidade global.",
        "Plausibilidade: altitude radial esferica +/-100 km; nao e altitude geodetica.",
        "Ruido com n=4 pode ser ajustado exatamente; resíduo nao nulo nao implica falha com n>4.",
    ])
    conclusoes.append(f"Arquivos em {raiz / 'results'}; figuras={gerar_figuras}.")
    arquivo_log = raiz / "results" / "logs" / "experiments_C.log"
    arquivo_log.parent.mkdir(parents=True, exist_ok=True)
    arquivo_log.write_text("\n".join(log + conclusoes) + "\n", encoding="utf-8")
    print("\n".join(conclusoes))


def executar_eixo_c(*, seed: int = SEED_EIXO_C, sigma_m: float = SIGMA_VALIDACAO_M,
                     tol_passo_m: float = 1e-6, max_iter: int = 50,
                     diretorio_saida: Path | str = RAIZ_PROJETO,
                     gerar_figuras: bool = True) -> dict[str, list[dict]]:
    """Executa C.1–C.5 e retorna as cinco tabelas exportadas em results/csv.

    Mesma semente/argumentos reproduzem os CSVs; timestamps do log variam.
    Falhas numéricas de cenários permanecem nos dados e não interrompem a CLI.
    """
    _validar_parametros(seed, sigma_m, tol_passo_m, max_iter)
    tabelas = {chave: [] for chave in NOMES_CSV}
    parametros = dict(seed=seed, tol_passo_m=tol_passo_m, max_iter=max_iter)
    sigmas = [0.0] if sigma_m == 0 else [0.0, float(sigma_m)]
    rng = np.random.default_rng(seed)
    for estudo, geometrias in _geometrias_estudos():
        _executar_geometrias(tabelas, geometrias, sigmas, rng, estudo, **parametros)
    selecionada = _investigar_espurias(tabelas, **parametros)
    raiz = Path(diretorio_saida)
    for chave, nome in NOMES_CSV.items():
        _escrever_csv(raiz / "results" / "csv" / f"exp3_{nome}.csv", tabelas[chave])
    if gerar_figuras:
        _gerar_figuras(
            raiz, tabelas["resumo"], tabelas["historico"],
            tabelas["parada"], tabelas["bacia"], selecionada,
        )
    _escrever_log(raiz, tabelas, selecionada, gerar_figuras, sigma_m=sigma_m, **parametros)
    return tabelas


def main() -> None:
    """CLI; código 0 inclui falhas experimentais, código 2 indica argumentos inválidos."""
    parser = argparse.ArgumentParser(description="Eixo C: convergência de Gauss–Newton; unidades em metros.")
    parser.add_argument("--seed", type=int, default=SEED_EIXO_C, help="Semente não negativa (padrão: 303).")
    parser.add_argument("--sigma", type=float, default=SIGMA_VALIDACAO_M,
                        help="Ruído gaussiano em m (padrão: 5); inclui também sigma=0.")
    parser.add_argument("--tol-passo", type=float, default=1e-6, help="Tolerância do passo em m (padrão: 1e-6).")
    parser.add_argument("--max-iter", type=int, default=50, help="Limite principal (padrão: 50); C3 tem varredura própria.")
    parser.add_argument("--saida", type=Path, default=RAIZ_PROJETO, help="Diretório base para results/ e figs/.")
    parser.add_argument("--sem-figuras", action="store_true", help="Somente tabelas e log; dispensa Matplotlib.")
    args = parser.parse_args()
    try:
        executar_eixo_c(seed=args.seed, sigma_m=args.sigma, tol_passo_m=args.tol_passo,
                        max_iter=args.max_iter, diretorio_saida=args.saida,
                        gerar_figuras=not args.sem_figuras)
    except (ValueError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
