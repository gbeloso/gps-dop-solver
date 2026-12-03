"""Testes unitários para src.solvers e src.gauss_newton."""

from __future__ import annotations

import unittest

import numpy as np

from src.gauss_newton import resolver_gauss_newton
from src.geometry import (
    B_REAL_PADRAO_M,
    CONSTELACAO_BOA_DEG,
    R_ORBITA_M,
    R_TERRA_M,
    construir_matriz_g,
    gerar_constelacao_por_az_el,
    simular_pseudodistancias,
)
from src.solvers import (
    erro_ortogonalidade,
    qr_householder,
    qr_mgs,
    solve_normal_equations,
    solve_qr_householder,
    solve_qr_mgs,
)


class TestSolvers(unittest.TestCase):
    """Testes unitários para o módulo src.solvers."""

    def test_preservacao_dtype_float32(self) -> None:
        """Garante que ne, qr_hh e qr_mgs preservem np.float32 sem promoção."""
        x_ref = np.array([0.0, 0.0, R_TERRA_M], dtype=np.float64)
        s = gerar_constelacao_por_az_el(CONSTELACAO_BOA_DEG, x_ref_m=x_ref, raio_orbita_m=R_ORBITA_M)
        G32 = construir_matriz_g(s, x_ref, dtype=np.float32)
        r32 = np.array([1.5, -0.5, 2.0, -1.0], dtype=np.float32)

        d_ne = solve_normal_equations(G32, r32)
        d_hh, Q_hh = solve_qr_householder(G32, r32)
        d_mgs, Q_mgs = solve_qr_mgs(G32, r32)

        self.assertEqual(d_ne.dtype, np.float32)
        self.assertEqual(d_hh.dtype, np.float32)
        self.assertEqual(Q_hh.dtype, np.float32)
        self.assertEqual(d_mgs.dtype, np.float32)
        self.assertEqual(Q_mgs.dtype, np.float32)

        ref64, _, _, _ = np.linalg.lstsq(G32.astype(np.float64), r32.astype(np.float64), rcond=None)
        np.testing.assert_allclose(d_ne, ref64, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(d_hh, ref64, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(d_mgs, ref64, rtol=1e-5, atol=1e-5)
        self.assertLess(erro_ortogonalidade(Q_hh), 1e-6)
        self.assertLess(erro_ortogonalidade(Q_mgs), 1e-6)

    def test_fatoracao_qr_reconstrucao_e_triangularidade(self) -> None:
        """Verifica G = Q @ R e triangularidade superior de R em Householder e MGS."""
        x_ref = np.array([0.0, 0.0, R_TERRA_M], dtype=np.float64)
        s = gerar_constelacao_por_az_el(CONSTELACAO_BOA_DEG, x_ref_m=x_ref, raio_orbita_m=R_ORBITA_M)
        for dtype, tol in ((np.float64, 1e-14), (np.float32, 1e-5)):
            G = construir_matriz_g(s, x_ref, dtype=dtype)
            for fn in (qr_householder, qr_mgs):
                Q, R = fn(G)
                self.assertEqual(Q.dtype, dtype)
                self.assertEqual(R.dtype, dtype)
                np.testing.assert_allclose(Q @ R, G, rtol=tol, atol=tol)
                np.testing.assert_allclose(np.tril(R, k=-1), 0.0, atol=tol)


class TestGaussNewton(unittest.TestCase):
    """Testes unitários para o módulo src.gauss_newton."""

    def test_convergencia_sem_ruido(self) -> None:
        """Verifica recuperação exata de (x_real, b_real) quando sigma = 0."""
        x_real = np.array([0.0, 0.0, R_TERRA_M], dtype=np.float64)
        s = gerar_constelacao_por_az_el(CONSTELACAO_BOA_DEG, x_ref_m=x_real, raio_orbita_m=R_ORBITA_M)
        rho = simular_pseudodistancias(s, x_real, B_REAL_PADRAO_M, ruido_m=None)

        for metodo in ("ne", "qr_hh", "qr_mgs"):
            res = resolver_gauss_newton(
                satelites_m=s,
                rho_m=rho,
                x_inicial_m=np.zeros(3, dtype=np.float64),
                b_inicial_m=0.0,
                metodo_linear=metodo,
                tol_passo_m=1e-6,
                max_iter=30,
            )
            self.assertTrue(res.convergiu, msg=f"Não convergiu com {metodo}")
            np.testing.assert_allclose(res.x_m, x_real, atol=1e-6)
            self.assertAlmostEqual(res.b_m, B_REAL_PADRAO_M, places=6)


if __name__ == "__main__":
    unittest.main()
