# Eixo C — Convergência de Gauss–Newton, Casos de Não Convergência e Solução Espúria

Este documento reúne a metodologia, a justificativa numérica e os resultados medidos do **Eixo C** do projeto *Trilateração: o problema do GPS* (UNIFESP), produzidos por `python -m src.experiments_C` (semente `303`, `sigma = 5 m`, `tol_passo = 1e-6 m`, `max_iter = 50`, solver `qr_hh` em `float64`, Python `3.11.6`, NumPy `1.26.2`, log em `results/logs/experiments_C.log`).

> **Origem das posições dos satélites (declaração explícita):** Nenhuma efeméride real foi utilizada ou inventada. Todas as posições dos satélites são **sintéticas**, geradas a partir de pares angulares `(azimute, elevação)` em graus e raio orbital nominal $R_{\text{órbita}} = 26\,560\,000\text{ m}$ (com variação controlada de até $\pm 2\%$ nas constelações de busca e nas geometrias quase colineares), projetados sobre a esfera orbital por `satelite_na_orbita` em `src/geometry.py`.

---

## 1. Modelo, Solver e Histórico por Iteração (C.1)

Resolve-se o sistema de pseudodistâncias

$$\rho_i = \|\mathbf{x} - \mathbf{s}_i\|_2 + b + \varepsilon_i, \qquad i = 1, \dots, n,$$

com estado verdadeiro simulado $\mathbf{x}_{\text{real}} = (0,\; 0,\; 6\,371\,000)^\top\text{ m}$ e $b_{\text{real}} = 3\,000\text{ m}$. Em cada iteração $k$, o método de Gauss–Newton lineariza o resíduo $r_i(\mathbf{x}_k, b_k) = \rho_i - (\|\mathbf{x}_k - \mathbf{s}_i\|_2 + b_k)$ usando a matriz de geometria $G$ com linhas $G_i = [-\mathbf{u}_i^\top,\; 1]$, $\mathbf{u}_i = (\mathbf{s}_i - \mathbf{x}_k)/\|\mathbf{s}_i - \mathbf{x}_k\|_2$ e resolve o passo $\Delta_k$ por mínimos quadrados ($G \Delta_k \approx \mathbf{r}_k$) via fatoração QR por Householder em `float64` (Strang & Borre, 1997; Burden, Faires & Burden, 2016).

Os dois chutes iniciais obrigatórios em C.1 são:
- **Centro da Terra (`centro`):** $(\mathbf{x}_0, b_0) = (0, 0, 0, 0)\text{ m}$ (erro espacial inicial de $6\,371\,000\text{ m}$).
- **A 10 km da solução (`10km`):** $(\mathbf{x}_0, b_0) = (10\,000,\; 0,\; 6\,371\,000,\; 0)\text{ m}$ (erro espacial inicial de $10\,000\text{ m}$).

### Fatos observados no experimento (C.1)

Extraídos diretamente de `results/logs/experiments_C.log` e `results/csv/exp3_convergencia_historico.csv`:

| Cenário | Iterações | Motivo parada | Classificação | Erro pos. final (m) | Resíduo final $\|\mathbf{r}\|$ (m) | $\kappa_2(G)$ |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| `boa_sigma0_centro` | 6 | `tol_passo` | `raiz_verdadeira` | $1{,}920 \times 10^{-9}$ | $7{,}451 \times 10^{-9}$ | 3,8135 |
| `boa_sigma0_10km` | 3 | `tol_passo` | `raiz_verdadeira` | $5{,}890 \times 10^{-9}$ | $3{,}725 \times 10^{-9}$ | 3,8135 |
| `boa_sigma5_centro` | 6 | `tol_passo` | `raiz_dados_ruidosos` | $4{,}303$ | $5{,}268 \times 10^{-9}$ | 3,8135 |
| `boa_sigma5_10km` | 3 | `tol_passo` | `raiz_dados_ruidosos` | $4{,}303$ | $3{,}725 \times 10^{-9}$ | 3,8135 |
| `ruim_sigma0_centro` | 6 | `tol_passo` | `raiz_verdadeira` | $1{,}816 \times 10^{-7}$ | $5{,}268 \times 10^{-9}$ | 766,167 |
| `ruim_sigma0_10km` | 4 | `tol_passo` | `raiz_verdadeira` | $2{,}016 \times 10^{-7}$ | $0$ | 766,167 |
| `ruim_sigma5_centro` | 6 | `tol_passo` | `raiz_dados_ruidosos` | $1\,009{,}309$ | $9{,}856 \times 10^{-9}$ | 766,093 |
| `ruim_sigma5_10km` | 4 | `tol_passo` | `raiz_dados_ruidosos` | $1\,009{,}309$ | $0$ | 766,093 |
| `oito_sigma0_centro` | 6 | `tol_passo` | `raiz_verdadeira` | $3{,}854 \times 10^{-9}$ | $5{,}268 \times 10^{-9}$ | 5,24175 |
| `oito_sigma0_10km` | 3 | `tol_passo` | `raiz_verdadeira` | $5{,}247 \times 10^{-9}$ | $7{,}451 \times 10^{-9}$ | 5,24175 |
| `oito_sigma5_centro` | 6 | `tol_passo` | `minimo_nao_nulo` | $11{,}001$ | $10{,}130$ | 5,24174 |
| `oito_sigma5_10km` | 3 | `tol_passo` | `minimo_nao_nulo` | $11{,}001$ | $10{,}130$ | 5,24174 |

Histórico completo de `boa_sigma0_centro` (`exp3_convergencia_historico.csv`):

| $k$ | $\|\Delta_k\|$ (m) | $\|\mathbf{r}_k\|$ (m) | Erro pos. (m) | Erro estado $e_k$ (m) | Ordem empírica $p_k$ |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0 | — | $7{,}560 \times 10^{6}$ | $6{,}371 \times 10^{6}$ | $6{,}371 \times 10^{6}$ | `NaN` (`menos_de_tres_estados`) |
| 1 | $7{,}726 \times 10^{6}$ | $1{,}663 \times 10^{6}$ | $1{,}252 \times 10^{6}$ | $1{,}772 \times 10^{6}$ | `NaN` (`menos_de_tres_estados`) |
| 2 | $1{,}716 \times 10^{6}$ | $5{,}042 \times 10^{4}$ | $3{,}901 \times 10^{4}$ | $5{,}528 \times 10^{4}$ | $2{,}7092$ |
| 3 | $5{,}523 \times 10^{4}$ | $50{,}77$ | $39{,}36$ | $55{,}76$ | $1{,}9898$ |
| 4 | $55{,}76$ | $5{,}176 \times 10^{-5}$ | $4{,}013 \times 10^{-5}$ | $5{,}685 \times 10^{-5}$ | $1{,}9997$ |
| 5 | $5{,}685 \times 10^{-5}$ | $5{,}268 \times 10^{-9}$ | $3{,}516 \times 10^{-9}$ | $3{,}524 \times 10^{-9}$ | `NaN` (`piso_numerico`) |
| 6 | $4{,}372 \times 10^{-9}$ | $7{,}451 \times 10^{-9}$ | $1{,}920 \times 10^{-9}$ | $1{,}923 \times 10^{-9}$ | `NaN` (`piso_numerico`) |

---

## 2. Estimativa da Ordem de Convergência (C.2)

A ordem local é estimada a partir de três erros consecutivos em relação à solução de referência ($e_k = \|\mathbf{z}_k - \mathbf{z}^*\|_2$, onde $\mathbf{z}^* = (\mathbf{x}_{\text{real}}, b_{\text{real}})$ quando $\sigma = 0$ e $\mathbf{z}^*$ é o mínimo local obtido por SVD com duplo início quando $\sigma > 0$):

$$p_k = \frac{\ln(e_k / e_{k-1})}{\ln(e_{k-1} / e_{k-2})}.$$

Estados com $e \le \text{piso}$ (arredondamento em `float64` amplificado por $\kappa_2(G)$) ou sem redução estrita são descartados como `NaN` com motivo explícito, evitando artefatos numéricos.

### Fatos observados no experimento (C.2)

Para partida no centro da Terra (`experiments_C.log`):
- `boa_sigma0_centro`: $[2{,}7092,\; 1{,}9898,\; 1{,}9997]$
- `boa_sigma5_centro`: $[2{,}7092,\; 1{,}9898,\; 1{,}9997]$
- `ruim_sigma0_centro`: $[2{,}8480,\; 1{,}9989,\; 2{,}0027]$
- `ruim_sigma5_centro`: $[2{,}8482,\; 1{,}9989,\; 2{,}0027]$
- `oito_sigma0_centro`: $[2{,}7360,\; 2{,}0028,\; 1{,}9979]$
- `oito_sigma5_centro`: $[2{,}7360,\; 2{,}0028,\; 1{,}9954]$

Na partida a $10\text{ km}$, o método atinge o piso numérico em 2–3 iterações, deixando menos de três estados úteis acima do piso (sem estimativa válida de $p_k$).

### Explicação teórica (C.2)

O Hessiano exato da função objetivo $\phi(\mathbf{z}) = \frac{1}{2}\|\mathbf{r}(\mathbf{z})\|_2^2$ é

$$\nabla^2 \phi(\mathbf{z}) = G(\mathbf{z})^\top G(\mathbf{z}) - \sum_{i=1}^n r_i(\mathbf{z}) H_i(\mathbf{z}),$$

onde o bloco espacial de $H_i$ é $(I_3 - \mathbf{u}_i \mathbf{u}_i^\top)/\|\mathbf{s}_i - \mathbf{x}\|_2$. O método de Gauss–Newton aproxima $\nabla^2 \phi$ apenas por $G^\top G$.
- Quando o resíduo na solução é nulo ($\mathbf{r}(\mathbf{z}^*) = \mathbf{0}$, como em $\sigma = 0$ ou em sistemas determinados $n = 4$), o termo desprezado anula-se na solução e Gauss–Newton coincide assintoticamente com o método de Newton, resultando em convergência quadrática local ($p = 2$) sob hipótese de posto completo de $G(\mathbf{z}^*)$ *(afirmação a ser demonstrada formalmente)*.
- Em `oito_sigma5_centro` ($n = 8$, $\sigma = 5\text{ m}$), o resíduo final é não nulo ($\|\mathbf{r}\| = 10{,}13\text{ m}$), mas como as distâncias satélite–receptor são da ordem de $2 \times 10^7\text{ m}$, o termo $|r_i|/\|\mathbf{s}_i - \mathbf{x}\|_2 \sim 5 \times 10^{-7} \ll 1$ é minúsculo frente a $G^\top G$. Assim, nos 3 pontos acima do piso numérico, a ordem observada permanece próxima de $2$ ($1{,}9954$ em $k = 4$), embora teoricamente a taxa assintótica de Gauss–Newton com resíduo não nulo seja linear com constante proporcional à curvatura ponderada pelo resíduo *(afirmação a ser demonstrada)*.
- O valor inicial $p_2 \approx 2{,}71\text{–}2{,}85$ reflete o regime **transiente** (erro caindo de $6\,371\text{ km}$ para $55\text{ km}$), e não uma ordem assintótica superior a 2.

---

## 3. Critério de Parada: Escolha e Justificativa (C.3)

Adota-se $\|\Delta_k\|_2 < \text{tol}$ com padrão $\text{tol} = 10^{-6}\text{ m}$ e salvaguarda `max_iter = 50`.

### Fatos observados no experimento (C.3)

Na varredura sobre `oito` (partida no centro, `experiments_C.log` e `exp3_criterio_parada.csv`):
- **Sem ruído ($\sigma = 0$):** para $\text{tol} \in \{10^{-2}, 10^{-4}\}\text{ m}$ para em 5 iterações (`erro_pos` $= 3{,}20 \times 10^{-9}\text{ m}$); para $\text{tol} \in \{10^{-6}, 10^{-8}\}\text{ m}$ para em 6 iterações (`erro_pos` $= 3{,}85 \times 10^{-9}\text{ m}$); para $\text{tol} = 10^{-10}\text{ m}$ exige **16 iterações** sem ganho prático (`erro_pos` $= 3{,}09 \times 10^{-9}\text{ m}$).
- **Com ruído ($\sigma = 5\text{ m}$):** para $\text{tol} \in \{10^{-6}, 10^{-8}\}\text{ m}$ para em 6 iterações (`erro_pos` $= 11{,}001\text{ m}$, $\|\mathbf{r}\| = 10{,}130\text{ m}$); para $\text{tol} = 10^{-10}\text{ m}$, **atinge `max_iter = 50` sem satisfazer o critério** (`nao_convergencia`), embora a posição já estivesse estabilizada em $11{,}001\text{ m}$ desde $k = 5$.
- **Limite `max_iter`:** com `max_iter = 5`, encerra por limite antes da tolerância $10^{-6}\text{ m}$; com `max_iter` $\in \{10, 25, 50\}$, converge em 6 iterações.

### Justificativa

1. $\|\Delta_k\|_2 < 10^{-6}\text{ m}$ controla o **incremento numérico** (abaixo de $1\text{ }\mu\text{m}$, várias ordens de grandeza menor que o erro físico induzido por $\sigma = 5\text{ m}$), e não o erro físico em si.
2. Por outro lado, o erro de arredondamento ao avaliar $\rho_i - \|\mathbf{x} - \mathbf{s}_i\|_2$ em `float64` (com grandezas de $\sim 2{,}6 \times 10^7\text{ m}$ e $\varepsilon_{\text{mach}} \approx 2{,}22 \times 10^{-16}$) é da ordem de $10^{-9}\text{ m}$. Exigir $\text{tol} = 10^{-10}\text{ m}$ fica abaixo do piso de arredondamento e provoca estagnação (50 iterações no caso ruidoso). Logo, $\text{tol} = 10^{-6}\text{ m}$ situa-se confortavelmente acima do piso de arredondamento e muito abaixo da escala métrica do problema, com `max_iter = 50` protegendo contra divergência ou estagnação em geometrias degeneradas.

---

## 4. Investigação (1): Geometrias em que Gauss–Newton Não Converge (C.4)

Foram construídos e testados três grupos de candidatos degenerados:
1. **Satélites quase coplanares / anel de elevação constante perturbado (`anel_delta`):** 5 satélites em elevação $30^\circ$ igualmente espaçados em azimute e 1 satélite em $30^\circ + \delta$, com $\delta \in \{1,\; 10^{-3},\; 10^{-6},\; 10^{-9}\}^\circ$.
2. **Satélites distintos quase colineares com o receptor (`colinear_delta`):** 4 satélites em elevações distintas $(90^\circ - \delta,\; 90^\circ - 0{,}8\delta,\; 90^\circ - 0{,}6\delta,\; 90^\circ - 0{,}4\delta)$ e raios orbitais distintos $(0{,}985,\; 0{,}995,\; 1{,}005,\; 1{,}015)\,R_{\text{órbita}}$, com $\delta \in \{1,\; 10^{-2},\; 10^{-4}\}^\circ$.
3. **Satélites idênticos (`repetidos`):** 4 satélites na mesma posição.

### Fatos observados no experimento (C.4)

Extraídos de `results/logs/experiments_C.log`:
- **Anel quase coplanar (`anel_delta`):**
  - `anel_0.001_sigma0_centro`: **não converge** (`it=50, max_iter`), $\kappa_2(G) = 2{,}59 \times 10^5$.
  - `anel_1e-06_sigma0_10km`: **não converge** (`it=50, max_iter`), `erro_pos` $= 2{,}41 \times 10^7\text{ m}$, $\|\mathbf{r}\| = 9{,}98 \times 10^7\text{ m}$.
  - `anel_1e-06_sigma5_centro`: **diverge até matriz singular** (`it=10, matriz_singular`), `erro_pos` $= 5{,}58 \times 10^{19}\text{ m}$, posto numérico $3$.
  - `anel_1e-09_sigma5_centro` e `10km`: **não convergem** (`it=50, max_iter`), `erro_pos` $\sim 2{,}3\text{–}3{,}8 \times 10^{17}\text{ m}$, posto $3$.
  - `anel_1e-09_sigma0_centro`: para por `tol_passo` em 9 iterações com $\|\mathbf{r}\| = 0$, mas com `erro_pos` $= 165{,}66\text{ m}$ e $\kappa_2(G) = 2{,}59 \times 10^{11}$ (`inconclusivo`).
- **Satélites quase colineares com o receptor (`colinear_delta`):**
  - `colinear_1_sigma5_centro` e `10km`: **não convergem** (`it=50, max_iter`), `erro_pos` $= 14\,790{,}77\text{ m}$, $\kappa_2(G) = 9{,}79 \times 10^4$.
  - `colinear_0.01_sigma5_centro` e `10km`: **divergem em 5 iterações** (`matriz_singular`), `erro_pos` $= 3{,}27 \times 10^{51}\text{ m}$ e $4{,}13 \times 10^{24}\text{ m}$, posto $1$.
  - `colinear_0.0001_sigma0_10km`: **diverge mesmo sem ruído** em 5 iterações (`matriz_singular`), `erro_pos` $= 1{,}97 \times 10^{21}\text{ m}$, posto $1$.
  - `colinear_0.0001_sigma0_centro`: para por `tol_passo` em 10 iterações com $\|\mathbf{r}\| = 0$, mas `erro_pos` $= 9\,649{,}13\text{ m}$ e $\kappa_2(G) = 9{,}78 \times 10^{12}$ (`inconclusivo`).
- **Satélites repetidos (`repetidos`):** falha imediata na iteração 1 (`matriz_singular`, posto $1$, $\kappa_2(G) = \infty$).

### Explicação teórica (C.4)

Em cada passo, Gauss–Newton resolve $G \Delta_k \approx \mathbf{r}_k$, onde $G_i = [-\mathbf{u}_i^\top, 1]$.
- **Anel quase coplanar ($\delta \to 0$):** todos os versores têm quase a mesma componente vertical $u_{i,3} \approx \sin(30^\circ) = 0{,}5$, de modo que a 3ª coluna de $G$ torna-se quase proporcional à 4ª coluna (de uns). Logo, $G$ aproxima-se de perda de posto ($\sigma_4(G) \to 0$, $\kappa_2(G) \to \infty$), amplificando perturbações (ruído ou não linearidade do passo) em saltos espaciais gigantescos na direção vertical acoplada ao relógio $b$.
- **Satélites quase colineares com o receptor ($\delta \to 0$):** todos os versores $\mathbf{u}_i$ apontam quase na mesma direção $\mathbf{u}_0$, tornando todas as linhas de $G$ quase idênticas (posto numérico tendendo a $1$). Pequenos resíduos geram passos $\Delta_k$ enormes que jogam $\mathbf{x}_k$ para distâncias de $10^{21}\text{–}10^{51}\text{ m}$, onde todos os vetores $\mathbf{s}_i - \mathbf{x}_k$ ficam numericamente paralelos em `float64`, colapsando o posto de $G$ para $1$ e encerrando o método por matriz singular.

### Conjectura (C.4)

- Em sistemas sobredeterminados ($n > 4$) ou com regularização de passo (como amortecimento de Levenberg–Marquardt ou busca linear), espera-se que a divergência explosiva nos regimes moderadamente mal condicionados ($\kappa_2(G) \sim 10^5\text{–}10^8$) possa ser contida, embora a incerteza física proporcional a $\text{PDOP} \times \sigma$ permaneça intrínseca à geometria (não testado neste script).

---

## 5. Investigação (2): A Solução Espúria e sua Região de Partida (C.5)

### Explicação geométrica e algébrica (por que a solução espúria existe)

Considere o sistema exato sem ruído com $n = 4$ satélites (Strang & Borre, 1997; Enge, 1994):

$$\|\mathbf{x} - \mathbf{s}_i\|_2 = \rho_i - b, \qquad i = 0, 1, 2, 3.$$

1. **Elevando ao quadrado** (o que requer posteriormente verificar a condição de sinal $\rho_i - b \ge 0$):
   $$\|\mathbf{x}\|_2^2 - 2\mathbf{s}_i^\top \mathbf{x} + \|\mathbf{s}_i\|_2^2 = \rho_i^2 - 2\rho_i b + b^2.$$
2. **Subtraindo a equação $i = 0$ das equações $i = 1, 2, 3$**, os termos quadráticos $\|\mathbf{x}\|_2^2$ e $b^2$ cancelam-se exatamente:
   $$2(\mathbf{s}_i - \mathbf{s}_0)^\top \mathbf{x} = \left(\|\mathbf{s}_i\|_2^2 - \|\mathbf{s}_0\|_2^2 - \rho_i^2 + \rho_0^2\right) + 2(\rho_i - \rho_0)\,b, \qquad i = 1, 2, 3.$$
   Geometricamente, para um $b$ fixo, cada equação define o plano radical da interseção de duas esferas; os 3 planos definem uma reta afim em $\mathbb{R}^3$ parametrizada linearmente por $b$:
   $$\mathbf{x}(b) = \mathbf{a} + \mathbf{d}\,b,$$
   desde que os 4 satélites não sejam coplanares (matriz $2[\mathbf{s}_i - \mathbf{s}_0]$ de posto 3).
3. **Substituindo $\mathbf{x}(b)$ na equação $i = 0$**, obtém-se uma **equação quadrática em $b$**:
   $$(\|\mathbf{d}\|_2^2 - 1)\,b^2 + 2\big((\mathbf{a} - \mathbf{s}_0)^\top \mathbf{d} + \rho_0\big)\,b + \big(\|\mathbf{a} - \mathbf{s}_0\|_2^2 - \rho_0^2\big) = 0.$$
   Geometricamente, trata-se da interseção da reta $\mathbf{x}(b)$ com o cone de luz / hiperboloide de pseudodistância em $\mathbb{R}^3 \times \mathbb{R}$, que admite **até duas raízes reais** $( \mathbf{x}^{(1)}, b^{(1)} )$ e $( \mathbf{x}^{(2)}, b^{(2)} )$.
4. Quando **ambas** satisfazem $\rho_i - b \ge 0$ para todo $i$ (isto é, nenhuma pertence ao ramo negativo do cone gerado ao elevar ao quadrado), existem **duas soluções exatas distintas** com resíduo rigorosamente nulo: a posição real na superfície terrestre e uma **solução espúria** tipicamente refletida para fora da constelação orbital (altitude muito superior à superfície da Terra), descartada fisicamente em receptores reais por plausibilidade de altitude (Strang & Borre, 1997; Enge, 1994).

### Fatos observados no experimento (caso concreto `busca_07` e bacia de atração)

Na busca controlada sobre 2 constelações oficiais (`boa`, `ruim`) e 64 constelações sintéticas de alta elevação ($60^\circ\text{–}85^\circ$, raios orbitais em $\pm 2\%$ de $26\,560\text{ km}$), 19 constelações apresentaram duas raízes válidas nas equações originais. O caso selecionado `busca_07` (`exp3_solucoes_espurias.csv` e `experiments_C.log`) possui:

- **Raiz verdadeira (candidata 0):**
  - $\mathbf{x}^{(0)} = (9{,}88 \times 10^{-8},\; 3{,}03 \times 10^{-8},\; 6\,371\,000{,}00)^\top\text{ m}$, $b^{(0)} = 3\,000{,}00\text{ m}$
  - Raio: $6\,371{,}00\text{ km}$ | Resíduo: $3{,}73 \times 10^{-9}\text{ m}$
- **Raiz espúria válida (candidata 1):**
  - $\mathbf{x}^{(1)} = (-5\,548\,442{,}24,\; -636\,698{,}20,\; 28\,678\,396{,}57)^\top\text{ m}$, $b^{(1)} = 16\,520\,771{,}49\text{ m}$
  - Raio: $29\,217{,}14\text{ km}$ (**fora da órbita nominal de $26\,560\text{ km}$**, erro espacial de $22\,995{,}88\text{ km}$)
  - Resíduo nas equações originais: $7{,}45 \times 10^{-9}\text{ m}$ (sinal $\rho_i - b^{(1)} > 0$ válido para os 4 satélites)
  - Condicionamento na raiz espúria: $\kappa_2(G) = 23{,}423$ (menor que $\kappa_2(G) = 831{,}733$ na raiz verdadeira!).

**Mapeamento da região de partida em `busca_07` com $b_0 = 0\text{ m}$ (`exp3_bacia_espuria.csv` e `figs/exp3_bacia_espuria.png`):**
- **Varredura 1D** ao longo da reta $\mathbf{x}_0(t) = (1 - t)\mathbf{x}_{\text{real}} + t\mathbf{x}_{\text{espúria}}$ ($17$ pontos, $t \in [-0{,}2,\; 1{,}4]$):
  - $14$ pontos convergiram à raiz verdadeira ($t \in [-0{,}2,\; 0{,}8]$ e $t \in [1{,}2,\; 1{,}4]$).
  - **$3$ pontos convergiram à raiz espúria:** $t \in \{0{,}9,\; 1{,}0,\; 1{,}1\}$ (raios iniciais entre $26\,921\text{ km}$ e $31\,514\text{ km}$, isto é, acima da casca orbital dos satélites e na vizinhança da raiz espúria).
- **Grade 2D** ($31 \times 31 = 961$ pontos, $b_0 = 0$) no plano gerado por $\mathbf{e}_z$ e pela projeção horizontal da raiz espúria $\mathbf{e}_{\text{lat}}$, cobrindo $u_{\text{lat}} \in [-25\,000,\; 25\,000]\text{ km}$ e $z \in [-10\,000,\; 45\,000]\text{ km}$:
  - **428 pontos** convergiram à raiz verdadeira (incluindo o centro da Terra e toda a vizinhança da superfície terrestre).
  - **19 pontos** convergiram à raiz espúria, concentrados na região **acima/além da constelação de satélites**, com raios iniciais no intervalo $[19\,451{,}5,\; 42\,165{,}0]\text{ km}$ e $z_0 \in [4\,666{,}7,\; 41\,333{,}3]\text{ km}$.
  - **514 pontos** não convergiram (divergência para matriz singular em partidas muito distantes ou em regiões de fronteira não linear).
- Nas constelações `boa` e `ruim`, apenas a raiz verdadeira foi validada nas equações originais (a segunda raiz algébrica violou a condição de sinal $\rho_i - b \ge 0$ ou o resíduo original), e partidas distantes a $2 R_{\text{órbita}}$ divergiram por matriz singular.

### Conjectura (C.5)

- A bacia de atração da raiz espúria sob $b_0 = 0$ aparenta ser relativamente estreita na seção testada em `busca_07` (19 de 961 pontos), mas conjectura-se que ela se alargue significativamente caso o chute inicial de viés do relógio $b_0$ esteja próximo de $b^{(1)} \approx 1{,}65 \times 10^7\text{ m}$ (como sugerido pela convergência em 3 iterações em `espuria_busca_07_perto_candidata_1`), e que a inclusão de um 5º satélite ($n \ge 5$) elimine a segunda interseção exata no caso sem ruído (não testado sistematicamente aqui).

---

## 6. Referências

- BURDEN, Richard L.; FAIRES, J. Douglas; BURDEN, Annette M. *Numerical Analysis*. 10. ed. Boston: Cengage Learning, 2016.
- ENGE, Per K. The global positioning system: Signals, measurements, and performance. *International Journal of Wireless Information Networks*, v. 1, n. 2, p. 83–105, 1994.
- STRANG, Gilbert; BORRE, Kai. *Linear Algebra, Geodesy, and GPS*. Wellesley: Wellesley-Cambridge Press, 1997.
