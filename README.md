# gps-dop-solver

Projeto de Cálculo Numérico (UNIFESP) — **Trilateração: o problema do GPS**.

Modela e resolve o sistema não linear de pseudodistâncias

$$\rho_i = \|\mathbf{x} - \mathbf{s}_i\| + b + \varepsilon_i, \qquad i = 1, \dots, n,$$

com incógnitas $\mathbf{x} \in \mathbb{R}^3$ (posição do receptor) e $b \in \mathbb{R}$ (viés do relógio multiplicado por $c$), analisando os três eixos do projeto:

- **Eixo A (núcleo):** Diluição de Precisão ($\text{GDOP}$, $\text{PDOP}$, $\text{HDOP}$) *versus* condicionamento $\kappa_2(G)$ e propagação de erro $\text{PDOP} \times \sigma$.
- **Eixo B:** Equações Normais *versus* Fatoração QR (Householder como referência principal e Gram–Schmidt modificado em paralelo) em `float32` e `float64`.
- **Eixo C:** Convergência de Gauss–Newton (chute no centro da Terra vs. $10\text{ km}$, ordem de convergência, critério de parada, casos de não convergência e solução espúria).

> **Estado atual:** infraestrutura numérica, validação, Monte Carlo e Eixos B/C implementados; `executar_eixo_a()` ainda é um esqueleto. O [guia do Eixo C](docs/eixo_c.md) contém metodologia, resultados medidos e validação dos retornos.

## Estrutura do repositório

```text
gps-dop-solver/
├── src/
│   ├── __init__.py
│   ├── geometry.py          # Constantes em metros, (az, el) -> versor, G e resíduos r
│   ├── dop.py               # Q = (G^T G)^(-1), GDOP, PDOP, HDOP, SVD e kappa_2(G)
│   ├── solvers.py           # Equações normais, QR Householder e QR MGS (float32/float64)
│   ├── gauss_newton.py      # Solver Gauss–Newton e histórico por iteração
│   ├── montecarlo.py        # Simulação de Monte Carlo (default_rng, N_MC = 10_000)
│   ├── experiments_A.py     # Validação obrigatória + Eixo A
│   ├── experiments_B.py     # Eixo B (Equações Normais vs. Householder vs. MGS)
│   └── experiments_C.py     # Eixo C (convergência e casos espúrios)
├── tests/
│   ├── __init__.py
│   ├── test_skeleton.py     # Solvers lineares e Gauss–Newton
│   └── test_validation_dop.py # Geometria e validação da tabela DOP
├── docs/
│   ├── main.tex             # Relatório técnico em LaTeX
│   ├── referencias.bib      # Referências bibliográficas
│   └── eixo_c.md            # Metodologia, resultados medidos e validação do Eixo C
├── results/
│   ├── csv/                 # Tabelas numéricas em CSV (precisão completa)
│   └── logs/                # Logs de execução com metadados e versões
├── figs/                    # Figuras (.pdf / .png) para relatório LaTeX e Beamer
└── requirements.txt         # Dependências dos experimentos, gráficos e testes
```

## Convenções do projeto

- **Unidades:** todas as distâncias, posições, resíduos, ruídos ($\sigma$) e viés $b$ em **metros (`m`)**; ângulos de entrada em **graus (`deg`)**.
- **Referencial padrão:** $\mathbf{x}_{\text{real}} = (0,\; 0,\; 6\,371\,000{,}0)^\top\text{ m}$ (Polo Norte), $R_{\text{órbita}} = 26\,560\,000{,}0\text{ m}$.
- **Sementes aleatórias:** `np.random.default_rng` com sementes fixas em `src/geometry.py` (`42`, `101`, `202`, `303`).
- **CSVs:** UTF-8, separador `,`, ponto decimal `.`, cabeçalhos em `snake_case` com unidade como sufixo quando aplicável.

## Como preparar o ambiente e rodar

### 1. Criar e ativar o ambiente virtual

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Os exemplos seguintes usam `python` com o ambiente virtual ativo. Fora dele,
em sistemas sem esse atalho, use `python3`.

Instale as dependências dos experimentos, gráficos e testes em um único comando:

```powershell
python -m pip install -r requirements.txt
```

O arquivo único `requirements.txt` mantém as dependências e versões originais
do projeto e inclui Matplotlib para gerar os gráficos do Eixo C.
Os experimentos documentados foram executados com Python 3.10.12,
NumPy 2.2.6 e Matplotlib 3.10.9.
Com `--sem-figuras`, a execução do C exige apenas NumPy.

### 2. Executar os experimentos

Sempre a partir da raiz do repositório:

```powershell
python -m src.experiments_A
python -m src.experiments_B
python -m src.experiments_C
```

Os arquivos CSV serão gravados em `results/csv/` e os logs de execução em `results/logs/`.
O comando de `experiments_A` executa atualmente a validação obrigatória e o
Monte Carlo; a função de experimentos completos `executar_eixo_a()` ainda é um esqueleto.

#### Eixo C — Convergência de Gauss–Newton

Para executar com os parâmetros padrão ou consultar as opções:

```powershell
python -m src.experiments_C
python -m src.experiments_C --help
```

| Opção | Padrão | Significado |
| --- | --- | --- |
| `--seed` | `303` | Semente dos experimentos reproduzíveis |
| `--sigma` | `5` | Desvio-padrão do ruído em metros; sempre inclui também o caso sem ruído |
| `--tol-passo` | `1e-6` | Tolerância da norma do passo em metros |
| `--max-iter` | `50` | Limite de iterações dos cenários principais |
| `--saida` | Raiz do repositório | Diretório base para criar `results/` e `figs/` |
| `--sem-figuras` | Desativado | Gera somente CSVs e log, dispensando Matplotlib |

Exemplos para gerar resultados em pastas separadas, fora deste repositório:

```powershell
python -m src.experiments_C --seed 303 --sigma 5 --tol-passo 1e-6 --max-iter 50 --saida ../eixo-c-saida
python -m src.experiments_C --sigma 0 --saida ../eixo-c-sem-ruido
python -m src.experiments_C --max-iter 1 --sem-figuras --saida ../eixo-c-limite
```

`--sigma 0` executa apenas os casos sem ruído. O estudo do critério de parada
possui varreduras próprias: tolerâncias `1e-2`, `1e-4`, `1e-6`, `1e-8`, `1e-10 m`
e limites 5, 10, 25 e 50. Na varredura de tolerância fixa-se `--max-iter`; na de
limites fixa-se `--tol-passo`. Assim, `--max-iter 1` ainda executa os casos dessa
segunda varredura com seus respectivos limites.

Repetir a execução na mesma pasta substitui os arquivos de mesmo nome.
Uma execução com `--sem-figuras` não atualiza gráficos deixados por execuções
anteriores; use uma pasta separada para comparar configurações.

### 3. Executar os testes

```powershell
python -m unittest discover -s tests -v
```

### 4. Saídas esperadas

O Eixo C gera **seis CSVs, um log e cinco gráficos PNG**. Com `--sem-figuras`,
gera somente os seis CSVs e o log. Todas as posições de satélites são **sintéticas**,
geradas a partir de `(azimute, elevação)` e raio orbital nominal de `26.560 km` (sem
efemérides reais). Os caminhos abaixo são relativos à raiz do repositório ou ao
diretório informado em `--saida`:

| Arquivo | Conteúdo |
| --- | --- |
| `results/csv/exp3_convergencia_resumo.csv` | Uma linha por cenário, com parâmetros, iterações, motivo da parada, posição/viés finais, erros e classificação |
| `results/csv/exp3_convergencia_historico.csv` | Estado inicial `k=0` e atualizações, com passo, resíduo no mesmo estado, erros, ordem empírica e diagnósticos |
| `results/csv/exp3_criterio_parada.csv` | Comparação das tolerâncias e dos limites de iteração |
| `results/csv/exp3_solucoes_espurias.csv` | Candidatas algébricas, validações/rejeições e execuções de Gauss–Newton para investigar outras raízes |
| `results/csv/exp3_bacia_espuria.csv` | Mapeamento 1D e 2D (com `b_0 = 0`) da região de partida que converge à raiz verdadeira, à raiz espúria ou falha |
| `results/csv/exp3_observacoes.csv` | Coordenadas dos satélites e pseudodistâncias, permitindo recalcular os resíduos |
| `results/logs/experiments_C.log` | Parâmetros, versões Python/NumPy, diagnósticos por cenário e conclusões medidas |
| `figs/exp3_erro.png` | Erro do estado em relação à referência por iteração, em escala logarítmica |
| `figs/exp3_ordem.png` | Estimativas válidas da ordem de convergência |
| `figs/exp3_iteracoes.png` | Comparação do número de iterações por geometria, ruído e chute |
| `figs/exp3_parada.png` | Efeito da tolerância no número de iterações e no erro físico |
| `figs/exp3_bacia_espuria.png` | Mapa 2D da bacia de atração da raiz espúria versus raiz verdadeira (`b_0 = 0`) |
