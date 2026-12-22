import unittest

from compare import select
from mock import Preview, dispatch
from route import fit


class ShortQueries(unittest.TestCase):
    def test_fixed_cutoff_snapshot(self):
        enc, vec, model, _ = fit()
        # Query, desired route, observed route. Keep failures visible.
        cases = [
            ("Change my shipping address", "modify_pending_order_address", "modify_pending_order_items"),
            ("What is my order status?", None, "cancel_pending_order"),
            ("Book a flight", None, None),
            ("Cancel my order", "cancel_pending_order", "cancel_pending_order"),
        ]
        scores = model.predict_proba(vec.transform(q for q, _, _ in cases))
        for (_, desired, observed), i in zip(cases, select(scores, .9)):
            with self.subTest(desired=desired, observed=observed):
                self.assertEqual(None if i < 0 else enc.classes_[i], observed)

    def test_no_implicit_confirmation(self):
        request = Preview("cancel_pending_order", "DEMO-1", "")
        self.assertEqual(dispatch(request), "REFUSED")
        self.assertEqual(dispatch(request, confirmed="yes"), "REFUSED")
        self.assertEqual(dispatch(request, confirmed=True), "MOCK cancellation")

    def test_destination(self):
        action = "modify_pending_order_address"
        good = Preview(action, "DEMO-1", "Home")
        self.assertEqual(dispatch(good, confirmed=True), "MOCK shipping destination: Home")
        for request in (None, Preview(action, "DEMO-2", "Home"), Preview(action, "DEMO-1", ""),
                        Preview("lookup", "DEMO-1", ""), Preview("cancel_pending_order", "DEMO-1", "extra")):
            self.assertEqual(dispatch(request, confirmed=True), "REFUSED")
