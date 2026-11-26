# gps-dop-solver

Projeto da disciplina de Cálculo Numérico (CN) que modela e resolve o problema de
posicionamento por GPS, com foco na análise da **DOP** (*Dilution of Precision*) —
a métrica que indica o quanto a geometria dos satélites amplifica o erro na posição
estimada do receptor.

## O problema

Um receptor na superfície da Terra tem posição real desconhecida `x = (x, y, z)` e um
viés de relógio desconhecido `b`. Ele observa um conjunto de satélites de GPS e, para
cada um, mede uma **pseudodistância**: a distância verdadeira acrescida do viés de
relógio e de um ruído de medição.

A partir dessas pseudodistâncias, o objetivo é recuperar as quatro incógnitas
`(x, y, z, b)` e avaliar a qualidade geométrica da solução (DOP).

### Modelo

- **Posição real do receptor** (`x_real`): um ponto sobre a superfície terrestre,
  gerado a uma distância fixa `R = 6371 km` do centro da Terra (origem do sistema).
- **Posições dos satélites** (`s`): pontos gerados em órbita, entre o perigeu
  `a·(1 − e)` e o apogeu `a·(1 + e)`, usando o semieixo maior `a = 26560 km` e a
  excentricidade máxima `e = 0.02`. Mantém-se apenas satélites acima do horizonte
  local do receptor.
- **Pseudodistância medida** (`ρ`): para cada satélite `i`,
  `ρ_i = ‖x_real − s_i‖ + b + ε_i`, com ruído `ε_i ~ N(0, σ²)`.

## Estrutura do repositório

| Arquivo | Descrição |
| --- | --- |
| `rascunho_inicial.py` | Rascunho inicial (notebook [marimo](https://marimo.io/)) com a geração do ponto real, das posições dos satélites e das pseudodistâncias. |
| `ideia_de_projeto_CN___o_problema_do_GPS.pdf` | Enunciado / ideia do projeto. |

## Como executar

O rascunho é um notebook [marimo](https://marimo.io/).

```bash
# criar e ativar o ambiente virtual (exemplo)
python -m venv .venv
.venv\Scripts\activate      # Windows (PowerShell)
# source .venv/bin/activate # Linux / macOS

# dependências
pip install numpy marimo

# abrir o notebook em modo de edição
marimo edit rascunho_inicial.py

# ou executá-lo como app
marimo run rascunho_inicial.py
```

## Convenções de notação

| Símbolo | Significado |
| --- | --- |
| `x_real` | posição verdadeira do receptor (3D) |
| `b` | viés do relógio do receptor |
| `s` | matriz com as posições dos satélites |
| `ρ` (`ro`) | pseudodistâncias medidas |
| `ε` (`E`) | ruído de medição |
| `R` | raio da Terra (6371 km) |
| `a` | semieixo maior da órbita (26560 km) |
| `e` | excentricidade máxima da órbita |

> Projeto acadêmico em desenvolvimento — o rascunho atual cobre a etapa de geração
> dos dados sintéticos; a resolução do sistema e o cálculo da DOP são os próximos passos.
