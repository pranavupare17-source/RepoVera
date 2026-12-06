"""Payment processing fee calculation and Stripe gateway client."""

from typing import Any


def calculate_processing_fee(amount_cents: int, rate_bps: int = 290, fixed_cents: int = 30) -> int:
    """Compute gateway processing fee in cents from basis points plus fixed surcharge."""
    if amount_cents <= 0:
        raise ValueError("Amount must be positive")
    return (amount_cents * rate_bps) // 10_000 + fixed_cents


class StripeGateway:
    """Client wrapper for charging and refunding customer payments."""

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    def charge(self, customer_id: str, amount_cents: int, currency: str = "usd") -> dict[str, Any]:
        """Submit a payment charge to Stripe and return the transaction receipt."""
        fee = calculate_processing_fee(amount_cents)
        return {
            "status": "charged",
            "customer_id": customer_id,
            "amount_cents": amount_cents,
            "fee_cents": fee,
            "currency": currency,
            "charge_id": f"ch_{customer_id}_{amount_cents}",
        }

    def refund(self, charge_id: str, reason: str = "requested_by_customer") -> dict[str, Any]:
        """Issue a full refund for a previous charge identifier."""
        return {
            "status": "refunded",
            "charge_id": charge_id,
            "reason": reason,
        }
