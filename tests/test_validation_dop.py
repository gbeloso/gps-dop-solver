"""Testes de validação para src.geometry e src.dop contra a tabela do enunciado.

Compara os valores calculados de GDOP, PDOP e kappa_2(G) para as geometrias
Boa e Ruim contra os valores da tabela obrigatória do PDF, reportando a
diferença real (absoluta e relativa), e verifica a invariância de G em relação
ao raio orbital.
"""

from __future__ import annotations

import unittest

import numpy as np

from src.dop import calcular_dop_e_condicao, calcular_matriz_q
from src.geometry import (
    CONSTELACAO_BOA_DEG,
    CONSTELACAO_RUIM_DEG,
    R_ORBITA_M,
    R_TERRA_M,
    az_el_para_versor,
    construir_matriz_g,
    gerar_constelacao_por_az_el,
)

# Alvos da tabela obrigatória do PDF (com tolerância de arredondamento da tabela)
ALVOS_BOA = {
    "gdop": (2.150, 5e-4),
    "pdop": (1.973, 5e-4),
    "kappa2_g": (3.81, 5e-3),
}

ALVOS_RUIM = {
    "gdop": (272.19, 5e-3),
    "pdop": (193.99, 5e-3),
    "kappa2_g": (766.17, 5e-3),
}


def _reportar_comparacao(
    rotulo: str,
    metricas_obtidas: dict[str, float],
    alvos: dict[str, tuple[float, float]],
) -> None:
    """Imprime relatório detalhado das diferenças reais frente à tabela do PDF."""
    print(f"\n=== Validação: {rotulo} ===")
    print(
        f"{'Métrica':<10} {'Obtido':>16} {'Alvo PDF':>12} "
        f"{'Diff abs':>14} {'Diff rel (%)':>14} {'Tol':>10}"
    )
    for nome, (alvo, tol) in alvos.items():
        obtido = metricas_obtidas[nome]
        diff_abs = obtido - alvo
        diff_rel_pct = 100.0 * abs(diff_abs) / abs(alvo)
        print(
            f"{nome:<10} {obtido:>16.10f} {alvo:>12.4f} "
            f"{diff_abs:>+14.6e} {diff_rel_pct:>14.6e} {tol:>10.1e}"
        )
    print(
        f"Complemento -> HDOP = {metricas_obtidas['hdop']:.10f} | "
        f"|GDOP - GDOP_svd| = {metricas_obtidas['diff_gdop_svd']:.3e}"
    )


class TestGeometry(unittest.TestCase):
    """Testes unitários para o módulo src.geometry."""

    def test_az_el_para_versor(self) -> None:
        """Verifica norma unitária e direções cardeais dos versores gerados."""
        u_zenite = az_el_para_versor(0.0, 90.0)
        u_norte = az_el_para_versor(0.0, 0.0)
        u_leste = az_el_para_versor(90.0, 0.0)
        u_sul = az_el_para_versor(180.0, 0.0)
        u_oeste = az_el_para_versor(270.0, 0.0)

        np.testing.assert_allclose(u_zenite, [0.0, 0.0, 1.0], atol=1e-15)
        np.testing.assert_allclose(u_norte, [0.0, 1.0, 0.0], atol=1e-15)
        np.testing.assert_allclose(u_leste, [1.0, 0.0, 0.0], atol=1e-15)
        np.testing.assert_allclose(u_sul, [0.0, -1.0, 0.0], atol=1e-15)
        np.testing.assert_allclose(u_oeste, [-1.0, 0.0, 0.0], atol=1e-15)

        for az, el in CONSTELACAO_BOA_DEG + CONSTELACAO_RUIM_DEG:
            u = az_el_para_versor(az, el)
            self.assertAlmostEqual(float(np.linalg.norm(u)), 1.0, places=15)

    def test_invariancia_raio_orbital(self) -> None:
        """Verifica e reporta que o raio orbital não altera a matriz G nem os DOPs."""
        x_ref = np.array([0.0, 0.0, R_TERRA_M], dtype=np.float64)
        raios_teste_m = (
            10_000_000.0,
            20_200_000.0,
            R_ORBITA_M,
            42_164_000.0,
            100_000_000.0,
        )

        print("\n=== Verificação de Invariância do Raio Orbital ===")
        for nome, constelacao in (
            ("Boa", CONSTELACAO_BOA_DEG),
            ("Ruim", CONSTELACAO_RUIM_DEG),
        ):
            s_ref = gerar_constelacao_por_az_el(
                constelacao, x_ref_m=x_ref, raio_orbita_m=R_ORBITA_M
            )
            G_ref = construir_matriz_g(s_ref, x_ref)
            m_ref = calcular_dop_e_condicao(G_ref)

            max_diff_g = 0.0
            max_diff_gdop = 0.0
            max_diff_pdop = 0.0
            max_diff_kappa = 0.0

            for raio_m in raios_teste_m:
                s = gerar_constelacao_por_az_el(
                    constelacao, x_ref_m=x_ref, raio_orbita_m=raio_m
                )
                G = construir_matriz_g(s, x_ref)
                m = calcular_dop_e_condicao(G)

                diff_g = float(np.max(np.abs(G - G_ref)))
                diff_gdop = abs(m.gdop - m_ref.gdop)
                diff_pdop = abs(m.pdop - m_ref.pdop)
                diff_kappa = abs(m.kappa2_g - m_ref.kappa2_g)

                max_diff_g = max(max_diff_g, diff_g)
                max_diff_gdop = max(max_diff_gdop, diff_gdop)
                max_diff_pdop = max(max_diff_pdop, diff_pdop)
                max_diff_kappa = max(max_diff_kappa, diff_kappa)

                print(
                    f"[{nome:<4}] R={raio_m:>13.1f} m | "
                    f"max|G-G_ref|={diff_g:.3e} | "
                    f"|dGDOP|={diff_gdop:.3e} | |dPDOP|={diff_pdop:.3e} | "
                    f"|dkappa2|={diff_kappa:.3e}"
                )

            self.assertLess(max_diff_g, 1e-14)
            self.assertLess(max_diff_gdop / m_ref.gdop, 1e-10)
            self.assertLess(max_diff_pdop / m_ref.pdop, 1e-10)
            self.assertLess(max_diff_kappa / m_ref.kappa2_g, 1e-10)


class TestDOP(unittest.TestCase):
    """Testes de validação de Q, GDOP, PDOP, HDOP e kappa_2(G)."""

    def _avaliar_constelacao(
        self,
        rotulo: str,
        constelacao: tuple[tuple[float, float], ...],
        alvos: dict[str, tuple[float, float]],
    ) -> None:
        x_ref = np.array([0.0, 0.0, R_TERRA_M], dtype=np.float64)
        s = gerar_constelacao_por_az_el(constelacao, x_ref_m=x_ref, raio_orbita_m=R_ORBITA_M)
        G = construir_matriz_g(s, x_ref)
        Q = calcular_matriz_q(G)
        m = calcular_dop_e_condicao(G)

        # Verifica que Q é inversa de G^T G
        np.testing.assert_allclose((G.T @ G) @ Q, np.eye(4), atol=1e-10)

        diff_gdop_svd = abs(m.gdop - m.gdop_svd)
        obtidos = {
            "gdop": m.gdop,
            "pdop": m.pdop,
            "hdop": m.hdop,
            "kappa2_g": m.kappa2_g,
            "diff_gdop_svd": diff_gdop_svd,
        }
        _reportar_comparacao(rotulo, obtidos, alvos)

        for nome, (alvo, tol) in alvos.items():
            diff = abs(obtidos[nome] - alvo)
            self.assertLessEqual(
                diff,
                tol,
                msg=(
                    f"{rotulo} — {nome}: obtido={obtidos[nome]:.10f}, "
                    f"alvo={alvo}, diff={obtidos[nome] - alvo:+.6e}, tol={tol}"
                ),
            )

        self.assertLess(diff_gdop_svd / m.gdop_svd, 1e-10)

    def test_validacao_geometria_boa(self) -> None:
        """Valida Geometria Boa contra a tabela do PDF e reporta a diferença real."""
        self._avaliar_constelacao("Geometria Boa", CONSTELACAO_BOA_DEG, ALVOS_BOA)

    def test_validacao_geometria_ruim(self) -> None:
        """Valida Geometria Ruim contra a tabela do PDF e reporta a diferença real."""
        self._avaliar_constelacao("Geometria Ruim", CONSTELACAO_RUIM_DEG, ALVOS_RUIM)


if __name__ == "__main__":
    unittest.main(verbosity=2)
