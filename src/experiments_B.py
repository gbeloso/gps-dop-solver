"""Experimentos do Eixo B (Equações Normais vs. Fatoração QR).

Responsabilidades previstas:
- Gerar família parametrizada de geometrias variando kappa_2(G) de ~10^0 até regimes
  severamente mal-condicionados.
- Comparar os três solvers ('ne', 'qr_hh', 'qr_mgs') em np.float32 e np.float64.
- Medir erro de posição em metros, verificar kappa_2(G^T G) = kappa_2(G)^2 e
  auditar a perda de ortogonalidade ||Q^T Q - I||_2 entre Householder e MGS.
- Identificar os limiares de kappa_2(G) onde os resultados divergem ou falham.
- Exportar CSVs em results/csv/ e log completo em results/logs/experiments_B.log.
"""

from __future__ import annotations


def executar_eixo_b() -> None:
    """Executa a varredura de condicionamento comparando NE, Householder e MGS."""
    raise NotImplementedError("Esqueleto: implementar experimentos do Eixo B.")


def main() -> None:
    """Ponto de entrada CLI para o Eixo B."""
    raise NotImplementedError("Esqueleto: implementar CLI de experiments_B.")


if __name__ == "__main__":
    main()
