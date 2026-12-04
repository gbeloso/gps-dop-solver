"""Testes unitários para os componentes do Eixo C em src.experiments_C."""

from __future__ import annotations

import unittest

import numpy as np

from src.experiments_C import (
    X_REAL,
    _geometrias_busca,
    _mapear_bacia_espuria,
    candidatas_algebricas,
    estimar_ordem,
    gerar_geometria_quase_colinear,
)
from src.geometry import E_MAX_ORBITA, R_ORBITA_M, construir_matriz_g, simular_pseudodistancias


class TestEixoC(unittest.TestCase):
    """Testes para estimativa de ordem, geometria quase colinear e raiz espúria."""

    def test_estimar_ordem_quadratica_e_rejeicoes(self) -> None:
        """Verifica recuperação de p ≈ 2 e rejeições por piso/monotonia."""
        ordem, motivo = estimar_ordem([1e-1, 1e-2, 1e-4])
        self.assertEqual(motivo, "ok")
        self.assertAlmostEqual(ordem, 2.0, places=10)

        ordem_piso, motivo_piso = estimar_ordem([1e-3, 1e-6, 1e-9])
        self.assertTrue(np.isnan(ordem_piso))
        self.assertEqual(motivo_piso, "piso_numerico")

        ordem_nao_dec, motivo_nao_dec = estimar_ordem([1e-1, 1e-2, 2e-2])
        self.assertTrue(np.isnan(ordem_nao_dec))
        self.assertEqual(motivo_nao_dec, "sem_reducao_estrita")

    def test_geometria_quase_colinear_distinta_e_mal_condicionada(self) -> None:
        """Garante 4 satélites distintos em órbita e kappa_2(G) muito alto."""
        s = gerar_geometria_quase_colinear(1e-2)
        self.assertEqual(s.shape, (4, 3))
        raios = np.linalg.norm(s, axis=1)
        self.assertTrue(np.all(np.abs(raios - R_ORBITA_M) <= E_MAX_ORBITA * R_ORBITA_M))
        # Todos os satélites devem ser espacialmente distintos
        for i in range(4):
            for j in range(i + 1, 4):
                self.assertGreater(float(np.linalg.norm(s[i] - s[j])), 1e4)
        G = construir_matriz_g(s, X_REAL[:3])
        sv = np.linalg.svd(G, compute_uv=False)
        self.assertGreater(sv[0] / sv[-1], 1e6)

    def test_candidatas_algebricas_e_bacia_busca_07(self) -> None:
        """Verifica duas raízes válidas e detecção das duas bacias em busca_07."""
        geom, s = next(c for c in _geometrias_busca(303) if c[0] == "busca_07")
        rho = simular_pseudodistancias(s, X_REAL[:3], X_REAL[3])
        candidatas, status = candidatas_algebricas(s, rho)
        self.assertEqual(status, "quadratica")
        validas = [c for c in candidatas if c["candidata_valida"]]
        self.assertEqual(len(validas), 2)

        tabelas: dict[str, list[dict]] = {"bacia": []}
        _mapear_bacia_espuria(tabelas, (geom, s, rho, candidatas), tol_passo_m=1e-6, max_iter=50)
        destinos_1d = {r["destino"] for r in tabelas["bacia"] if r["tipo_malha"] == "reta_1d"}
        destinos_2d = {r["destino"] for r in tabelas["bacia"] if r["tipo_malha"] == "grade_2d"}
        self.assertIn("raiz_verdadeira", destinos_1d)
        self.assertIn("raiz_espuria", destinos_1d)
        self.assertIn("raiz_verdadeira", destinos_2d)
        self.assertIn("raiz_espuria", destinos_2d)


if __name__ == "__main__":
    unittest.main()
