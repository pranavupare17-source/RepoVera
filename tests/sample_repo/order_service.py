"""Order lifecycle orchestration across auth, database, and payments."""

from typing import Any

from auth import TokenService
from database import DatabasePool, execute_query_with_retry
from payment_gateway import StripeGateway, calculate_processing_fee


class BaseService:
    """Common service base providing audit metadata."""

    service_name: str = "base"

    def health_check(self) -> dict[str, str]:
        """Return basic service liveness information."""
        return {"service": self.service_name, "status": "ok"}


class OrderService(BaseService):
    """Coordinates checkout validation, order charging, and cancellations."""

    service_name = "order_service"

    def __init__(
        self,
        token_service: TokenService,
        db_pool: DatabasePool,
        gateway: StripeGateway,
    ) -> None:
        self.token_service = token_service
        self.db_pool = db_pool
        self.gateway = gateway

    def validate_checkout(self, token: str, order_id: str, amount_cents: int) -> dict[str, Any]:
        """Verify caller token and initiate order processing."""
        claims = self.token_service.verify_token(token)
        return self.process_order(
            user_id=str(claims["user_id"]),
            order_id=order_id,
            amount_cents=amount_cents,
        )

    def process_order(self, user_id: str, order_id: str, amount_cents: int) -> dict[str, Any]:
        """Calculate fees, charge payment gateway, and persist order record."""
        fee = calculate_processing_fee(amount_cents)
        receipt = self.gateway.charge(user_id, amount_cents + fee)
        execute_query_with_retry(
            self.db_pool,
            "INSERT INTO orders (id, user_id, charge_id) VALUES (?, ?, ?)",
            (order_id, user_id, receipt["charge_id"]),
        )
        return {"order_id": order_id, "receipt": receipt, "fee": fee}

    def cancel_order(self, order_id: str, charge_id: str) -> dict[str, Any]:
        """Mark an order cancelled in the database and refund the payment charge."""
        execute_query_with_retry(
            self.db_pool,
            "UPDATE orders SET status = 'cancelled' WHERE id = ?",
            (order_id,),
        )
        refund_receipt = self.gateway.refund(charge_id)
        return {"order_id": order_id, "refund": refund_receipt}
