"""A synthetic dispatcher. Never import or invoke order services."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Preview:
    action: str
    order: str
    argument: str


def dispatch(request, *, confirmed=False):
    if confirmed is not True or not isinstance(request, Preview):
        return "REFUSED"
    if request.order != "DEMO-1":
        return "REFUSED"
    if request.action == "modify_pending_order_address" and request.argument in ("Home", "Office"):
        return "MOCK shipping destination: " + request.argument
    if request.action == "cancel_pending_order" and request.argument == "":
        return "MOCK cancellation"
    return "REFUSED"
