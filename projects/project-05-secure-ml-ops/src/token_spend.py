"""(MLA-C02) Token spend for the GenAI side of the fraud platform: read a month of model invocation logs (the shape
Bedrock model invocation logging writes to CloudWatch Logs / S3), attribute cost to applications, detect anomalous
days, and size two savings: routing simple work to a smaller model and caching the repeated system prompt.

Prices are ILLUSTRATIVE per-1K-token figures for a "large" and a "small" model - look up the models you use on the
Bedrock pricing page. In AWS, the same numbers come from the AWS/Bedrock CloudWatch metrics InputTokenCount and
OutputTokenCount (per ModelId), cost allocation tags on application inference profiles, and AWS Budgets alerts."""
import numpy as np
import pandas as pd

from aws_ml_course.labkit import out, table, write_json

PRICES = {"large-model": {"in": 0.003, "out": 0.015}, "small-model": {"in": 0.00025, "out": 0.00125}}
CACHE_READ_DISCOUNT = 0.9          # cached prompt tokens billed at ~10% (check your model's prompt caching terms)
APPS = {  # app: (model, requests/day, system-prompt tokens, user tokens, output tokens)
    "fraud-assistant": ("large-model", 900, 1800, 400, 250),
    "case-summariser": ("large-model", 2500, 600, 1200, 180),
    "customer-letters": ("small-model", 1200, 300, 200, 220),
}


def generate(seed: int = 9) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for day in range(30):
        for app, (model, rpd, sys_tok, user_tok, out_tok) in APPS.items():
            n = int(rng.normal(rpd, rpd * 0.08))
            growth = 1 + (0.03 * day if app == "fraud-assistant" else 0)     # context stuffing creeps up
            if app == "case-summariser" and day == 20:
                n *= 3                                                     # a retry loop after a timeout change
            rows.append({"day": day + 1, "app": app, "model": model, "requests": n,
                         "system_tokens": int(n * sys_tok * growth), "user_tokens": int(n * user_tok * growth),
                         "output_tokens": int(n * out_tok * rng.normal(1, 0.05))})
    df = pd.DataFrame(rows)
    df["input_tokens"] = df["system_tokens"] + df["user_tokens"]
    df["cost"] = [r.input_tokens / 1000 * PRICES[r.model]["in"] + r.output_tokens / 1000 * PRICES[r.model]["out"] for r in df.itertuples()]
    return df


def main():
    df = generate()
    by_app = df.groupby(["app", "model"]).agg(requests=("requests", "sum"), input_tokens=("input_tokens", "sum"),
                                              output_tokens=("output_tokens", "sum"), cost=("cost", "sum")).reset_index()
    by_app["cost_per_1k_requests"] = (by_app["cost"] / by_app["requests"] * 1000).round(2)
    by_app["cost"] = by_app["cost"].round(2)
    print(f"30 days of model invocations: {df['requests'].sum():,} requests, ${df['cost'].sum():,.2f}")
    table(by_app.to_dict("records"), ["app", "model", "requests", "input_tokens", "output_tokens", "cost", "cost_per_1k_requests"], floatfmt=",.2f")

    daily = df.groupby(["day", "app"])["cost"].sum().unstack()
    anomalies = []
    for app in daily.columns:
        s = daily[app]
        med, mad = s.median(), (s - s.median()).abs().median() or 1e-9
        for day, v in s.items():
            z = (v - med) / (1.4826 * mad)
            if z > 5:
                anomalies.append({"day": day, "app": app, "cost": round(v, 2), "typical": round(med, 2), "robust_z": round(z, 1)})
    first, last = daily["fraud-assistant"].iloc[:7].mean(), daily["fraud-assistant"].iloc[-7:].mean()
    print("\nanomalous days (robust z-score > 5 against the app's median day):")
    table(anomalies, ["day", "app", "cost", "typical", "robust_z"], floatfmt=".2f")
    print(f"trend: fraud-assistant daily cost grew {last / first - 1:.0%} over the month (input tokens per request creeping up)")

    cs = df[df.app == "case-summariser"]
    small = (cs["input_tokens"] / 1000 * PRICES["small-model"]["in"] + cs["output_tokens"] / 1000 * PRICES["small-model"]["out"]).sum()
    route_saving = cs["cost"].sum() - small
    fa = df[df.app == "fraud-assistant"]
    cache_saving = (fa["system_tokens"] / 1000 * PRICES["large-model"]["in"] * CACHE_READ_DISCOUNT).sum()
    savings = [{"action": "route case-summariser to the small model (if its eval suite still passes)", "monthly_saving": round(route_saving, 2)},
               {"action": "prompt caching for fraud-assistant's 1,800-token system prompt", "monthly_saving": round(cache_saving, 2)},
               {"action": "cap retries + alarm on InvocationCount for case-summariser (day 21 incident)",
                "monthly_saving": round(sum(a["cost"] - a["typical"] for a in anomalies), 2)}]
    print("\nsavings:")
    table(savings, ["action", "monthly_saving"], floatfmt=",.2f")
    print(f"total ${sum(s['monthly_saving'] for s in savings):,.2f} of ${df['cost'].sum():,.2f} per month. "
          "Guardrail: an AWS Budgets alert per application inference profile, and a CloudWatch anomaly detection alarm on InputTokenCount.")
    write_json(out("token_spend.json"), {"by_app": by_app.to_dict("records"), "anomalies": anomalies, "savings": savings,
                                         "total_cost": round(float(df["cost"].sum()), 2), "fraud_assistant_growth": round(last / first - 1, 3)})


if __name__ == "__main__":
    main()
