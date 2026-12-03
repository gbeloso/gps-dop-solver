## 1. Modelo de Medição e Premissas Estatísticas

Considere a posição verdadeira do receptor $\mathbf{x}_{\text{real}} \in \mathbb{R}^3$ e o viés verdadeiro do relógio $b_{\text{real}} \in \mathbb{R}$. Para $n$ satélites com posições conhecidas $\mathbf{s}_1, \dots, \mathbf{s}_n \in \mathbb{R}^3$, cada pseudodistância medida $\rho_i$ é modelada por:

$$
\rho_i = \|\mathbf{x}_{\text{real}} - \mathbf{s}_i\|_2 + b_{\text{real}} + \varepsilon_i, \qquad i = 1, \dots, n
$$

onde $\boldsymbol{\varepsilon} = [\varepsilon_1, \dots, \varepsilon_n]^\top$ é o vetor de ruídos de medição. Adotam-se as seguintes premissas estatísticas padrão para o ruído:

1. **Média nula ($\mathbb{E}[\varepsilon_i] = 0$):** os erros sistemáticos globais (como o atraso do relógio do receptor $b_{\text{real}}$) já foram explicitados na parte determinística do modelo; restam apenas flutuações aleatórias sem viés residual, oscilando em torno de zero.
2. **Variância constante ($\operatorname{Var}(\varepsilon_i) = \sigma^2$):** todas as medições de pseudodistância apresentam o mesmo grau de dispersão (desvio-padrão $\sigma$), independentemente do satélite observado.
3. **Independência entre canais ($\operatorname{Cov}(\varepsilon_i, \varepsilon_j) = 0$ para $i \neq j$):** o receptor rastreia cada satélite em canais independentes, de modo que os ruídos térmicos entre satélites distintos não são correlacionados.

Na forma matricial, essas hipóteses são sintetizadas por:

$$
\mathbb{E}[\boldsymbol{\varepsilon}] = \mathbf{0}, \qquad \operatorname{Cov}(\boldsymbol{\varepsilon}) = \mathbb{E}[\boldsymbol{\varepsilon}\boldsymbol{\varepsilon}^\top] = \sigma^2 I_n
$$

em que $I_n$ denota a matriz identidade de ordem $n \times n$.

---

## 2. Linearização e o Sistema para o Erro de Estimação

Definindo a função prevista pelo modelo determinístico como $\hat{\rho}_i(\mathbf{x}, b) = \|\mathbf{x} - \mathbf{s}_i\|_2 + b$, o vetor de resíduos avaliado exatamente na solução verdadeira $(\mathbf{x}_{\text{real}}, b_{\text{real}})$ corresponde puramente ao vetor de ruídos:

$$
r_i(\mathbf{x}_{\text{real}}, b_{\text{real}}) = \rho_i - \hat{\rho}_i(\mathbf{x}_{\text{real}}, b_{\text{real}}) = \left(\|\mathbf{x}_{\text{real}} - \mathbf{s}_i\|_2 + b_{\text{real}} + \varepsilon_i\right) - \left(\|\mathbf{x}_{\text{real}} - \mathbf{s}_i\|_2 + b_{\text{real}}\right) = \varepsilon_i
$$

ou seja, $\mathbf{r}(\mathbf{x}_{\text{real}}, b_{\text{real}}) = \boldsymbol{\varepsilon}$.

Agrupando os parâmetros verdadeiros em $\boldsymbol{\theta}_{\text{real}} = [\mathbf{x}_{\text{real}}^\top,\ b_{\text{real}}]^\top$ e supondo uma estimativa convergida $\hat{\boldsymbol{\theta}} = [\hat{\mathbf{x}}^\top,\ \hat{b}]^\top$ próxima da verdade, define-se o vetor de erro de estimação:

$$
\mathbf{e} = \hat{\boldsymbol{\theta}} - \boldsymbol{\theta}_{\text{real}} = \begin{bmatrix} \hat{\mathbf{x}} - \mathbf{x}_{\text{real}} \\ \hat{b} - b_{\text{real}} \end{bmatrix} = \begin{bmatrix} e_x \\ e_y \\ e_z \\ e_b \end{bmatrix}
$$

Expandindo $\hat{\rho}_i(\hat{\mathbf{x}}, \hat{b})$ em série de Taylor de 1ª ordem em torno de $(\mathbf{x}_{\text{real}}, b_{\text{real}})$:

$$
\hat{\rho}_i(\hat{\mathbf{x}}, \hat{b}) \approx \hat{\rho}_i(\mathbf{x}_{\text{real}}, b_{\text{real}}) + \frac{\partial \hat{\rho}_i}{\partial \mathbf{x}}(\mathbf{x}_{\text{real}}, b_{\text{real}})(\hat{\mathbf{x}} - \mathbf{x}_{\text{real}}) + \frac{\partial \hat{\rho}_i}{\partial b}(\mathbf{x}_{\text{real}}, b_{\text{real}})(\hat{b} - b_{\text{real}})
$$

Como $\frac{\partial \hat{\rho}_i}{\partial \mathbf{x}}(\mathbf{x}_{\text{real}}, b_{\text{real}}) = -\mathbf{u}_i^\top$, onde $\mathbf{u}_i = \frac{\mathbf{s}_i - \mathbf{x}_{\text{real}}}{\|\mathbf{s}_i - \mathbf{x}_{\text{real}}\|_2}$ é o versor que aponta do receptor ao satélite $i$, e $\frac{\partial \hat{\rho}_i}{\partial b} = 1$, a $i$-ésima linha da matriz de geometria $G \in \mathbb{R}^{n \times 4}$ é dada por $G_i = [-\mathbf{u}_i^\top \quad 1]$. Assim:

$$
\hat{\rho}_i(\hat{\mathbf{x}}, \hat{b}) \approx \hat{\rho}_i(\mathbf{x}_{\text{real}}, b_{\text{real}}) + G_i \mathbf{e}
$$

Sabendo que $\hat{\rho}_i(\mathbf{x}_{\text{real}}, b_{\text{real}}) = \rho_i - \varepsilon_i$, substituímos e rearranjamos os termos para isolar o resíduo no ponto estimado:

$$
\rho_i - \hat{\rho}_i(\hat{\mathbf{x}}, \hat{b}) \approx \varepsilon_i - G_i \mathbf{e} \implies \mathbf{r}(\hat{\mathbf{x}}, \hat{b}) \approx \boldsymbol{\varepsilon} - G\mathbf{e}
$$

Como o método de mínimos quadrados (Gauss–Newton) busca minimizar a norma do vetor de resíduos, assumimos que, no ponto ótimo estimado, o resíduo pós-ajuste é aproximadamente nulo ($\mathbf{r}(\hat{\mathbf{x}}, \hat{b}) \approx \mathbf{0}$). Logo:

$$
\mathbf{0} \approx \boldsymbol{\varepsilon} - G\mathbf{e} \implies G\mathbf{e} \approx \boldsymbol{\varepsilon}
$$

---

## 3. Solução de Mínimos Quadrados para o Erro

Como em geral há mais equações do que incógnitas ($n > 4$) e as medições contêm ruído aleatório $\boldsymbol{\varepsilon} \neq \mathbf{0}$, o sistema sobredeterminado $G\mathbf{e} = \boldsymbol{\varepsilon}$ raramente admite solução exata. Buscamos, portanto, a solução de mínimos quadrados que minimiza o quadrado da norma euclidiana da discrepância:

$$
\min_{\mathbf{e} \in \mathbb{R}^4} \|G\mathbf{e} - \boldsymbol{\varepsilon}\|_2^2 = \min_{\mathbf{e} \in \mathbb{R}^4} (G\mathbf{e} - \boldsymbol{\varepsilon})^\top (G\mathbf{e} - \boldsymbol{\varepsilon})
$$

Derivando em relação a $\mathbf{e}$ e igualando ao vetor nulo:

$$
2G^\top(G\mathbf{e} - \boldsymbol{\varepsilon}) = \mathbf{0} \implies G^\top(G\mathbf{e} - \boldsymbol{\varepsilon}) = \mathbf{0} \implies G^\top G\,\mathbf{e} = G^\top \boldsymbol{\varepsilon}
$$

Assumindo que $G$ possui posto completo de coluna ($4$), a matriz $G^\top G$ é inversível e obtemos:

$$
\mathbf{e} = (G^\top G)^{-1} G^\top \boldsymbol{\varepsilon}
$$

Definindo $A = (G^\top G)^{-1} G^\top \in \mathbb{R}^{4 \times n}$, o erro de estimação escreve-se como uma transformação linear do ruído:

$$
\mathbf{e} = A\boldsymbol{\varepsilon}
$$

---

## 4. Propagação da Covariância

Como a matriz $A$ depende exclusivamente da matriz de geometria $G$ (que é fixa para uma dada configuração de satélites), $A$ é **determinística**. Pela linearidade do operador esperança:

$$
\mathbb{E}[\mathbf{e}] = \mathbb{E}[A\boldsymbol{\varepsilon}] = A\,\mathbb{E}[\boldsymbol{\varepsilon}] = A\mathbf{0} = \mathbf{0}
$$

Assim, a matriz de covariância do vetor de erro $\mathbf{e}$ é dada por:

$$
\operatorname{Cov}(\mathbf{e}) = \mathbb{E}\!\left[(\mathbf{e} - \mathbb{E}[\mathbf{e}])(\mathbf{e} - \mathbb{E}[\mathbf{e}])^\top\right] = \mathbb{E}\!\left[\mathbf{e}\mathbf{e}^\top\right] = \mathbb{E}\!\left[A\boldsymbol{\varepsilon}\boldsymbol{\varepsilon}^\top A^\top\right]
$$

Extraindo a matriz determinística $A$ de dentro da esperança e substituindo $\mathbb{E}[\boldsymbol{\varepsilon}\boldsymbol{\varepsilon}^\top] = \operatorname{Cov}(\boldsymbol{\varepsilon}) = \sigma^2 I_n$:

$$
\operatorname{Cov}(\mathbf{e}) = A\,\mathbb{E}\!\left[\boldsymbol{\varepsilon}\boldsymbol{\varepsilon}^\top\right]A^\top = A(\sigma^2 I_n)A^\top = \sigma^2 A A^\top
$$

Calculando $A^\top$ e utilizando o fato de que $G^\top G$ é simétrica ($(G^\top G)^\top = G^\top G$):

$$
A^\top = \left((G^\top G)^{-1} G^\top\right)^\top = (G^\top)^\top \left((G^\top G)^{-1}\right)^\top = G \left((G^\top G)^\top\right)^{-1} = G(G^\top G)^{-1}
$$

Substituindo $A$ e $A^\top$ na expressão da covariância:

$$
\operatorname{Cov}(\mathbf{e}) = \sigma^2 \left[(G^\top G)^{-1} G^\top\right] \left[G(G^\top G)^{-1}\right] = \sigma^2 (G^\top G)^{-1} \underbrace{(G^\top G)(G^\top G)^{-1}}_{I_4} = \sigma^2 (G^\top G)^{-1}
$$

Pela definição $Q = (G^\top G)^{-1}$, concluímos:

$$
\operatorname{Cov}(\mathbf{e}) = \sigma^2 Q
$$

Observando os elementos da diagonal principal de $\operatorname{Cov}(\mathbf{e})$, extraímos as variâncias individuais de cada parâmetro estimado:

$$
\operatorname{Var}(e_x) = \sigma^2 Q_{11}, \qquad \operatorname{Var}(e_y) = \sigma^2 Q_{22}, \qquad \operatorname{Var}(e_z) = \sigma^2 Q_{33}, \qquad \operatorname{Var}(e_b) = \sigma^2 Q_{44}
$$

---

Restringindo a análise às três coordenadas espaciais, o vetor de erro de posição é $\mathbf{e}_{\text{pos}} = [e_x,\ e_y,\ e_z]^\top$, cujo quadrado da norma euclidiana é:

$$
\|\mathbf{e}_{\text{pos}}\|_2^2 = e_x^2 + e_y^2 + e_z^2
$$

Tomando a esperança matemática para obter o erro quadrático médio (MSE) de posição:

$$
\mathbb{E}\!\left[\|\mathbf{e}_{\text{pos}}\|_2^2\right] = \mathbb{E}[e_x^2] + \mathbb{E}[e_y^2] + \mathbb{E}[e_z^2]
$$

Como cada componente possui média nula ($\mathbb{E}[e_j] = 0$), vale $\mathbb{E}[e_j^2] = \operatorname{Var}(e_j)$ para todo $j \in \{x, y, z\}$. Logo:

$$
\mathbb{E}\!\left[\|\mathbf{e}_{\text{pos}}\|_2^2\right] = \sigma^2 Q_{11} + \sigma^2 Q_{22} + \sigma^2 Q_{33} = \sigma^2 (Q_{11} + Q_{22} + Q_{33})
$$

Extraindo a raiz quadrada para expressar o erro na mesma unidade de comprimento das medições (metros), obtemos o erro RMS de posição:

$$
\text{RMS}_{\text{pos}} = \sqrt{\mathbb{E}\!\left[\|\mathbf{e}_{\text{pos}}\|_2^2\right]} = \sqrt{\sigma^2 (Q_{11} + Q_{22} + Q_{33})} = \sqrt{Q_{11} + Q_{22} + Q_{33}} \cdot \sigma
$$

Dado que $\text{PDOP} = \sqrt{Q_{11} + Q_{22} + Q_{33}}$, estabelece-se finalmente que:

$$
\text{RMS}_{\text{pos}} = \text{PDOP} \times \sigma
$$