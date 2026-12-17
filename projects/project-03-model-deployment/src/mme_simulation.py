"""Multi-model endpoint (MME) simulation: 300 per-merchant models behind one endpoint with an LRU model cache.

SageMaker MME loads a model from S3 on first use and evicts the least recently used model when instance memory
is full. With skewed (Zipf) traffic most requests hit a few hot models, so a small cache serves most traffic and
one endpoint replaces hundreds. The cost is a cold-load latency on a miss."""
from collections import OrderedDict

import numpy as np

from common import HOURS_PER_MONTH, PRICE

from aws_ml_course.labkit import out, table, write_json

N_MODELS = 300
REQUESTS = 200_000
WARM_MS, COLD_MS = 8.0, 900.0          # warm inference vs download + load from S3


class LRUCache:
    def __init__(self, capacity: int):
        self.capacity, self.items, self.hits, self.misses, self.evictions = capacity, OrderedDict(), 0, 0, 0

    def get(self, key: int) -> bool:
        if key in self.items:
            self.items.move_to_end(key)
            self.hits += 1
            return True
        self.misses += 1
        self.items[key] = True
        if len(self.items) > self.capacity:
            self.items.popitem(last=False)
            self.evictions += 1
        return False


def traffic(skew: float, rng) -> np.ndarray:
    ranks = np.arange(1, N_MODELS + 1)
    p = ranks ** -skew
    p /= p.sum()
    return rng.choice(N_MODELS, size=REQUESTS, p=p)


def main():
    rng = np.random.default_rng(7)
    rows = []
    for skew in (1.2, 0.8, 0.0):
        stream = traffic(skew, rng)
        top10 = np.bincount(stream, minlength=N_MODELS)
        top10 = np.sort(top10)[::-1][:10].sum() / REQUESTS
        for capacity in (20, 60, 150):
            cache = LRUCache(capacity)
            lat = np.array([WARM_MS if cache.get(int(m)) else COLD_MS for m in stream])
            rows.append({"traffic": {1.2: "highly skewed", 0.8: "skewed", 0.0: "uniform"}[skew], "top10_share": round(float(top10), 3),
                         "cache_models": capacity, "hit_ratio": round(cache.hits / REQUESTS, 4), "evictions": cache.evictions,
                         "mean_ms": round(float(lat.mean()), 1), "p99_ms": round(float(np.percentile(lat, 99)), 1)})
    table(rows, ["traffic", "top10_share", "cache_models", "hit_ratio", "evictions", "mean_ms", "p99_ms"])
    single = N_MODELS * PRICE["ml.c5.large_hour"] * HOURS_PER_MONTH
    mme = 2 * PRICE["ml.m5.large_hour"] * HOURS_PER_MONTH
    serverless_note = "Serverless per model avoids idle cost but adds cold starts and per-endpoint limits."
    print(f"\n300 single-model endpoints (1 x ml.c5.large each): ~${single:,.0f}/month")
    print(f"1 multi-model endpoint (2 x ml.m5.large for availability): ~${mme:,.0f}/month ({single / mme:.0f}x cheaper)")
    good = [r for r in rows if r["traffic"] == "highly skewed" and r["cache_models"] == 60][0]
    bad = [r for r in rows if r["traffic"] == "uniform" and r["cache_models"] == 60][0]
    print(f"a 60-model cache serves {good['hit_ratio']:.0%} of requests warm with highly skewed traffic but only "
          f"{bad['hit_ratio']:.0%} with uniform traffic.\nMisses set the p99 (a cold load from S3), so MME fits many similar, "
          "long-tail models whose callers tolerate an occasional slow request.")
    print(serverless_note)
    write_json(out("mme_simulation.json"), {"results": rows, "monthly_single_endpoints": round(single), "monthly_mme": round(mme)})


if __name__ == "__main__":
    main()
