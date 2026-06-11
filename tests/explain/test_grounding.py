"""Tests for deterministic grounding (Stage-2 Task 7) — TDD: tests first.

`enforce_grounding` is the HARD guarantee of zero fabricated numbers: every
numeric token (digits, percentages, currency) and every NCT id in a rendered
sentence must be byte-identical to a slot value, else it returns False.

All tests are hermetic (pure Python, no LLM, no network).
"""

from __future__ import annotations

from axentra.explain.claims import ClaimSlot


def _slot(slot_id: str, value: str) -> ClaimSlot:
    return ClaimSlot(slot_id=slot_id, value=value, passage_locator="p::0")


# ---------------------------------------------------------------------------
# render_template
# ---------------------------------------------------------------------------


class TestRenderTemplate:
    def test_substitutes_single_placeholder(self) -> None:
        from axentra.explain.grounding import render_template

        slots = [_slot("amendment_rate", "62%")]
        rendered = render_template("Amended in {amendment_rate} of trials.", slots)

        assert rendered == "Amended in 62% of trials."

    def test_substitutes_multiple_placeholders(self) -> None:
        from axentra.explain.grounding import render_template

        slots = [
            _slot("amendment_rate", "62%"),
            _slot("support_n", "24 comparable trials"),
        ]
        rendered = render_template(
            "{amendment_rate} across {support_n}.",
            slots,
        )

        assert rendered == "62% across 24 comparable trials."


# ---------------------------------------------------------------------------
# enforce_grounding
# ---------------------------------------------------------------------------


class TestEnforceGrounding:
    def test_true_when_every_numeral_is_a_slot_value(self) -> None:
        from axentra.explain.grounding import enforce_grounding

        slots = [
            _slot("amendment_rate", "62%"),
            _slot("support_n", "24 comparable trials"),
        ]
        rendered = "Amended in 62% of 24 comparable trials."

        assert enforce_grounding(rendered, slots) is True

    def test_false_on_fabricated_percentage(self) -> None:
        """A percentage that is NOT a slot value must fail closed."""
        from axentra.explain.grounding import enforce_grounding

        slots = [_slot("amendment_rate", "62%")]
        # 73% was never in any slot — fabricated.
        rendered = "Amended in 73% of trials."

        assert enforce_grounding(rendered, slots) is False

    def test_false_on_fabricated_bare_number(self) -> None:
        from axentra.explain.grounding import enforce_grounding

        slots = [_slot("support_n", "24 comparable trials")]
        # 99 was never in any slot.
        rendered = "Across 99 comparable trials."

        assert enforce_grounding(rendered, slots) is False

    def test_false_on_fabricated_currency(self) -> None:
        from axentra.explain.grounding import enforce_grounding

        slots = [_slot("cost_biopsy", "$12,500")]
        rendered = "Each biopsy costs $99,000."

        assert enforce_grounding(rendered, slots) is False

    def test_true_on_grounded_currency(self) -> None:
        from axentra.explain.grounding import enforce_grounding

        slots = [_slot("cost_biopsy", "$12,500")]
        rendered = "Each biopsy costs $12,500."

        assert enforce_grounding(rendered, slots) is True

    def test_false_on_fabricated_nct_id(self) -> None:
        from axentra.explain.grounding import enforce_grounding

        slots = [_slot("comparator_nct", "NCT01234567")]
        rendered = "See trial NCT09999999 for details."

        assert enforce_grounding(rendered, slots) is False

    def test_true_on_grounded_nct_id(self) -> None:
        from axentra.explain.grounding import enforce_grounding

        slots = [_slot("comparator_nct", "NCT01234567")]
        rendered = "See trial NCT01234567 for details."

        assert enforce_grounding(rendered, slots) is True

    def test_true_when_no_numerals_present(self) -> None:
        """A sentence with no numerals/NCT ids is trivially grounded."""
        from axentra.explain.grounding import enforce_grounding

        slots = [_slot("amendment_rate", "62%")]
        rendered = "These trials were frequently amended."

        assert enforce_grounding(rendered, slots) is True

    def test_decimal_effect_size_grounded(self) -> None:
        from axentra.explain.grounding import enforce_grounding

        slots = [_slot("effect_size", "0.84")]
        rendered = "The effect size is 0.84."

        assert enforce_grounding(rendered, slots) is True

    def test_false_on_partial_decimal_match(self) -> None:
        """0.8 must not be accepted just because 0.84 is a slot value."""
        from axentra.explain.grounding import enforce_grounding

        slots = [_slot("effect_size", "0.84")]
        rendered = "The effect size is 0.8."

        assert enforce_grounding(rendered, slots) is False
