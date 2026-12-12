"""Testes unitários das regras de negócio da política de crédito."""
from __future__ import annotations

import unittest

from src.credit_policy import evaluate_credit_offer


class CreditPolicyTests(unittest.TestCase):
    def test_band_a_approved_with_30_percent_increase(self):
        decision = evaluate_credit_offer(
            pd_score=0.08,
            current_limit=100_000.0,
            latest_delay_m1=0,
        )
        self.assertEqual(decision.risk_band, "A")
        self.assertEqual(decision.offer_status, "APPROVED")
        self.assertEqual(decision.credit_score, 920)
        self.assertEqual(decision.approved_limit, 130_000.0)
        self.assertEqual(decision.interest_rate, 0.0199)

    def test_band_b_approved_with_10_percent_increase(self):
        decision = evaluate_credit_offer(
            pd_score=0.18,
            current_limit=50_000.0,
            latest_delay_m1=1,
        )
        self.assertEqual(decision.risk_band, "B")
        self.assertEqual(decision.offer_status, "APPROVED")
        self.assertEqual(decision.approved_limit, 55_000.0)
        self.assertEqual(decision.interest_rate, 0.0299)

    def test_band_c_approved_with_restriction(self):
        decision = evaluate_credit_offer(
            pd_score=0.28,
            current_limit=50_000.0,
            latest_delay_m1=0,
        )
        self.assertEqual(decision.risk_band, "C")
        self.assertEqual(decision.offer_status, "APPROVED_WITH_RESTRICTION")
        self.assertEqual(decision.approved_limit, 40_000.0)
        self.assertEqual(decision.interest_rate, 0.0449)

    def test_band_d_rejected(self):
        decision = evaluate_credit_offer(
            pd_score=0.45,
            current_limit=80_000.0,
            latest_delay_m1=0,
        )
        self.assertEqual(decision.risk_band, "D")
        self.assertEqual(decision.offer_status, "REJECTED")
        self.assertEqual(decision.approved_limit, 0.0)
        self.assertIsNone(decision.interest_rate)

    def test_hard_delinquency_rule_overrides_low_pd(self):
        decision = evaluate_credit_offer(
            pd_score=0.05,
            current_limit=100_000.0,
            latest_delay_m1=2,
        )
        self.assertEqual(decision.risk_band, "D")
        self.assertEqual(decision.offer_status, "REJECTED")
        self.assertEqual(decision.approved_limit, 0.0)
        self.assertEqual(decision.policy_reason, "bloqueio_atraso_recente_pay1>=2")

    def test_limit_floor_and_cap(self):
        low = evaluate_credit_offer(pd_score=0.05, current_limit=1_000.0, latest_delay_m1=0)
        high = evaluate_credit_offer(pd_score=0.05, current_limit=2_000_000.0, latest_delay_m1=0)
        self.assertEqual(low.approved_limit, 5_000.0)
        self.assertEqual(high.approved_limit, 1_500_000.0)


if __name__ == "__main__":
    unittest.main()
