"""Rule-based action playbook per business segment (no LLM needed)."""

from __future__ import annotations

PLAYBOOK: dict[str, dict[str, str]] = {
    "Champions": {
        "objective": "Protect and grow the most valuable base",
        "tactics": "VIP tier, early access to new boxes, referral rewards; no blanket discounts",
        "channel": "App push + personal email",
        "offer": "Free premium add-on every 3rd box",
        "kpi_to_watch": "Referral rate, share of revenue",
    },
    "Loyal Customers": {
        "objective": "Move up to Champions",
        "tactics": "Upsell annual plan, cross-sell new categories, loyalty points multiplier",
        "channel": "Email + in-app",
        "offer": "10% off when switching to annual plan",
        "kpi_to_watch": "AOV, plan upgrades",
    },
    "Potential Loyalists": {
        "objective": "Build a habit and reduce promo dependence",
        "tactics": "Convert one-off orders to subscription, curated bundles, wean off deep discounts",
        "channel": "Email nurture series",
        "offer": "First subscription box at 15% off, then full price",
        "kpi_to_watch": "Subscription conversion, discount rate",
    },
    "New Customers": {
        "objective": "Win the 2nd and 3rd order",
        "tactics": "Onboarding journey, product education, 2nd-order reminder at day 21",
        "channel": "Email + SMS",
        "offer": "Free shipping on 2nd order",
        "kpi_to_watch": "2nd-order rate within 45 days",
    },
    "Need Attention": {
        "objective": "Re-engage before they slip",
        "tactics": "Personalized recommendations, limited-time bundles",
        "channel": "Email",
        "offer": "Bundle deal valid 14 days",
        "kpi_to_watch": "Next-order rate",
    },
    "At Risk": {
        "objective": "Win back high-value lapsing customers (highest ROI)",
        "tactics": "Personal win-back email, survey on why they paused, pause-instead-of-cancel option",
        "channel": "Email + retargeting ads",
        "offer": "20% off next box + free gift",
        "kpi_to_watch": "Reactivation rate, recovered revenue",
    },
    "Hibernating": {
        "objective": "Low-cost reactivation",
        "tactics": "Seasonal campaign, new-product announcements, sunset if no response in 90 days",
        "channel": "Email (low frequency)",
        "offer": "Seasonal sampler at a discount",
        "kpi_to_watch": "Open-to-order rate, cost per reactivation",
    },
    "Lost": {
        "objective": "Minimize spend; learn why they left",
        "tactics": "One final win-back, exit survey, suppress from paid media",
        "channel": "Single email",
        "offer": "None or one-time 25% code",
        "kpi_to_watch": "Marketing cost saved",
    },
}

PRIORITY = {
    "At Risk": "P1", "Champions": "P1", "New Customers": "P1",
    "Loyal Customers": "P2", "Potential Loyalists": "P2", "Need Attention": "P2",
    "Hibernating": "P3", "Lost": "P3",
}


def action_for(label: str) -> dict[str, str]:
    """Return the playbook row for a label (suffixes like 'Lost 7' are handled)."""
    for name, row in PLAYBOOK.items():
        if label.startswith(name):
            return {"priority": PRIORITY[name], **row}
    return {"priority": "P3", **PLAYBOOK["Need Attention"]}
