"""Experimentos do Eixo C (Convergência do método de Gauss–Newton).

Responsabilidades previstas:
- Comparar convergência partindo do centro da Terra (0, 0, 0) vs. chute a 10 km (10_000 m).
- Estimar ordem empírica de convergência no caso sem ruído (resíduo nulo) e com ruído
  (resíduo não nulo, sobredeterminado vs. determinado).
- Avaliar sensibilidade do critério de parada adotado (tol_passo_m e max_iter).
- Caracterizar casos de não convergência e de convergência para a solução espúria
  (segunda interseção das esferas, fora da órbita).
- Exportar CSVs em results/csv/ e log completo em results/logs/experiments_C.log.
"""

from __future__ import annotations


def executar_eixo_c() -> None:
    """Executa os estudos de convergência, ordem e casos espúrios do Eixo C."""
    raise NotImplementedError("Esqueleto: implementar experimentos do Eixo C.")


def main() -> None:
    """Ponto de entrada CLI para o Eixo C."""
    raise NotImplementedError("Esqueleto: implementar CLI de experiments_C.")


if __name__ == "__main__":
    main()
