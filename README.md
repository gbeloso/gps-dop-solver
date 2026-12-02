# gps-dop-solver

Projeto de Cálculo Numérico (UNIFESP) — **Trilateração: o problema do GPS**.

Modela e resolve o sistema não linear de pseudodistâncias

$$\rho_i = \|\mathbf{x} - \mathbf{s}_i\| + b + \varepsilon_i, \qquad i = 1, \dots, n,$$

com incógnitas $\mathbf{x} \in \mathbb{R}^3$ (posição do receptor) e $b \in \mathbb{R}$ (viés do relógio multiplicado por $c$), analisando os três eixos do projeto:

- **Eixo A (núcleo):** Diluição de Precisão ($\text{GDOP}$, $\text{PDOP}$, $\text{HDOP}$) *versus* condicionamento $\kappa_2(G)$ e propagação de erro $\text{PDOP} \times \sigma$.
- **Eixo B:** Equações Normais *versus* Fatoração QR (Householder como referência principal e Gram–Schmidt modificado em paralelo) em `float32` e `float64`.
- **Eixo C:** Convergência de Gauss–Newton (chute no centro da Terra vs. $10\text{ km}$, ordem de convergência, critério de parada, casos de não convergência e solução espúria).

> **Estado atual:** estrutura de diretórios e esqueletos com docstrings criados (sem implementação lógica nas funções).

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
│   └── test_skeleton.py     # Suíte de testes (unittest)
├── results/
│   ├── csv/                 # Tabelas numéricas em CSV (precisão completa)
│   └── logs/                # Logs de execução com metadados e versões
├── figs/                    # Figuras (.pdf / .png) para relatório LaTeX e Beamer
├── main.tex                 # Relatório técnico em LaTeX
├── referencias.bib          # Referências bibliográficas (Strang & Borre; Enge; Burden et al.)
├── requirements.txt         # Dependências Python
└── rascunho_inicial.py      # Rascunho exploratório inicial (marimo, em km — não usar na produção)
```

## Convenções do projeto

- **Unidades:** todas as distâncias, posições, resíduos, ruídos ($\sigma$) e viés $b$ em **metros (`m`)**; ângulos de entrada em **graus (`deg`)**.
- **Referencial padrão:** $\mathbf{x}_{\text{real}} = (0,\; 0,\; 6\,371\,000{,}0)^\top\text{ m}$ (Polo Norte), $R_{\text{órbita}} = 26\,560\,000{,}0\text{ m}$.
- **Sementes aleatórias:** `np.random.default_rng` com sementes fixas em `src/geometry.py` (`42`, `101`, `202`, `303`).
- **CSVs:** UTF-8, separador `,`, ponto decimal `.`, cabeçalhos em `snake_case` com unidade como sufixo quando aplicável.

## Como preparar o ambiente e rodar

### 1. Criar e ativar o ambiente virtual

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1    # Windows (PowerShell)
# source .venv/bin/activate     # Linux / macOS
```

```powershell
pip install -r requirements.txt
```

### 2. Executar os experimentos (após implementação)

Sempre a partir da raiz do repositório:

```powershell
python -m src.experiments_A
python -m src.experiments_B
python -m src.experiments_C
```

Os arquivos CSV serão gravados em `results/csv/` e os logs de execução em `results/logs/`.

### 3. Executar os testes

```powershell
python -m unittest discover -s tests -v
```
