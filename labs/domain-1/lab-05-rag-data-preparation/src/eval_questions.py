"""Labelled evaluation set: question -> document that contains the answer, plus a reference answer."""
QUESTIONS = [
    ("How many days do I have to request a full refund?", "refund-policy", "You can request a full refund within 30 days of purchase."),
    ("When will my refund reach my card?", "refund-policy", "Refunds are issued to the original payment method within 5 to 10 business days."),
    ("Can I get money back on a monthly plan after a month?", "refund-policy", "Monthly plans are not refundable after 30 days."),
    ("Does an upgrade to premium apply right away?", "plan-upgrade", "Upgrades take effect immediately and the price difference is prorated."),
    ("When does a downgrade happen?", "plan-upgrade", "Downgrades take effect at the next renewal date."),
    ("How long is the password reset link valid?", "password-reset", "The reset link is valid for 60 minutes."),
    ("I use SSO, how do I change my password?", "password-reset", "Accounts with single sign-on must reset the password with their identity provider."),
    ("What formats can I export my usage data in?", "data-export", "You can export usage data as CSV or Parquet."),
    ("How long can I download an export?", "data-export", "Exports are available for download for 7 days."),
    ("How long does account deletion take?", "data-deletion", "Deletion requests are processed within 30 days."),
    ("Why do you keep billing records after deletion?", "data-deletion", "Billing records are retained for 7 years to meet tax obligations."),
    ("What credit do premium customers get if availability is below 99.9 percent?", "outage-credits", "Premium customers receive a 10 percent service credit."),
    ("Are basic plans eligible for outage credits?", "outage-credits", "Basic plans are not eligible for credits."),
    ("What is the request rate limit on the standard plan?", "api-limits", "Standard plans allow 50 requests per second."),
    ("What happens when I exceed the API rate limit?", "api-limits", "Exceeding the limit returns HTTP 429 with a Retry-After header."),
    ("Which identity provider protocols are supported for SSO?", "sso-setup", "Premium plans support SAML 2.0 and OIDC identity providers."),
]
