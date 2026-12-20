# Threat scenarios

_Owner: S1 · W1–W2_

These are design scenarios for everyday phishing, not real incidents. Each has a phishing example and, where useful, a genuine look-alike in `data/synthetic/stress_set.csv`, because a good detector must not flag ordinary account, billing and workplace mail.

| Scenario | What the attacker wants | Typical signals | Genuine look-alike |
| --- | --- | --- | --- |
| Account suspension / security alert | Steal log-in details | "Account suspended", verify within 24 hours, link to IP address or look-alike domain | Real new-sign-in alert that says to use the app |
| Parcel redelivery or customs fee | Steal card details | Failed delivery, small fee, shortened link | Real delivery-delay notice with no action needed |
| Tax refund or prize | Steal card or bank details | Unexpected money, claim link, free-mail reply-to | Real subscription renewal reminder |
| Shared document sign-in | Steal email credentials | "Sign in with your email and password", look-alike domain that may pass SPF/DKIM | Password reset the user asked for |
| Invoice or payment change | Redirect a payment | New bank account, urgency, reply-to mismatch | Real overdue invoice paid through the usual account |
| Payroll / direct-deposit change | Redirect a salary | Employee asks HR to change bank details from a personal address | Real payroll schedule notice |
| Boss impersonation (no link) | Gift cards or a transfer | Secrecy, urgency, free-mail sender, no link at all | Real urgent request from a colleague |
