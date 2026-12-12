"""Política de crédito bancária: converte PD em Score, Faixa de Risco, Limite e Taxa."""
from __future__ import annotations

from dataclasses import dataclass

MAX_OFFER_LIMIT = 1_500_000.0
MIN_APPROVED_LIMIT = 5_000.0

POLICY_TIERS = (
    # (max_pd_exclusive, risk_band, offer_status, limit_multiplier, interest_rate, reason)
    (0.12, "A", "APPROVED", 1.30, 0.0199, "faixa_A_baixo_risco_aumento_30pct"),
    (0.22, "B", "APPROVED", 1.10, 0.0299, "faixa_B_risco_moderado_baixo_aumento_10pct"),
    (0.35, "C", "APPROVED_WITH_RESTRICTION", 0.80, 0.0449, "faixa_C_risco_moderado_limite_cautelar"),
)


@dataclass(frozen=True)
class CreditOfferDecision:
    pd_score: float
    credit_score: int
    risk_band: str
    offer_status: str
    current_limit: float
    approved_limit: float
    interest_rate: float | None
    policy_reason: str


def _round_limit(amount: float) -> float:
    """Arredonda limite aprovado para múltiplos de 100 dentro dos limites da política."""
    bounded = min(MAX_OFFER_LIMIT, max(MIN_APPROVED_LIMIT, amount))
    return float(round(bounded, -2))


def evaluate_credit_offer(
    *,
    pd_score: float,
    current_limit: float,
    latest_delay_m1: int,
) -> CreditOfferDecision:
    """Aplica política de crédito combinando PD do modelo e regra dura de atraso."""
    pd_clamped = float(min(1.0, max(0.0, pd_score)))
    credit_score = int(round((1.0 - pd_clamped) * 1000))

    if latest_delay_m1 >= 2:
        return CreditOfferDecision(
            pd_score=round(pd_clamped, 4),
            credit_score=credit_score,
            risk_band="D",
            offer_status="REJECTED",
            current_limit=float(current_limit),
            approved_limit=0.0,
            interest_rate=None,
            policy_reason="bloqueio_atraso_recente_pay1>=2",
        )

    for max_pd, band, status, multiplier, rate, reason in POLICY_TIERS:
        if pd_clamped < max_pd:
            return CreditOfferDecision(
                pd_score=round(pd_clamped, 4),
                credit_score=credit_score,
                risk_band=band,
                offer_status=status,
                current_limit=float(current_limit),
                approved_limit=_round_limit(current_limit * multiplier),
                interest_rate=rate,
                policy_reason=reason,
            )

    return CreditOfferDecision(
        pd_score=round(pd_clamped, 4),
        credit_score=credit_score,
        risk_band="D",
        offer_status="REJECTED",
        current_limit=float(current_limit),
        approved_limit=0.0,
        interest_rate=None,
        policy_reason="faixa_D_alto_risco_credito_negado",
    )
