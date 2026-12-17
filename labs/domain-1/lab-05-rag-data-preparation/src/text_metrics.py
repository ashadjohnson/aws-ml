"""Reference-based text metrics used to evaluate generated answers (lessons D2-L10, D3-L10).

Implemented from scratch so you can see exactly what they measure:
- ROUGE-N: n-gram overlap (recall-oriented; F1 reported here)
- ROUGE-L: longest common subsequence F1
- BLEU: modified n-gram precision with a brevity penalty (smoothed, sentence level)
"""
import math
import re
from collections import Counter


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())


def ngrams(toks: list[str], n: int) -> Counter:
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def _f1(p: float, r: float) -> float:
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def rouge_n(candidate: str, reference: str, n: int = 1) -> float:
    c, r = ngrams(tokens(candidate), n), ngrams(tokens(reference), n)
    overlap = sum((c & r).values())
    return _f1(overlap / max(1, sum(c.values())), overlap / max(1, sum(r.values())))


def _lcs(a: list[str], b: list[str]) -> int:
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def rouge_l(candidate: str, reference: str) -> float:
    c, r = tokens(candidate), tokens(reference)
    lcs = _lcs(c, r)
    return _f1(lcs / max(1, len(c)), lcs / max(1, len(r)))


def bleu(candidate: str, reference: str, max_n: int = 2) -> float:
    c, r = tokens(candidate), tokens(reference)
    if not c:
        return 0.0
    log_p = 0.0
    for n in range(1, max_n + 1):
        cn, rn = ngrams(c, n), ngrams(r, n)
        log_p += math.log((sum((cn & rn).values()) + 1) / (sum(cn.values()) + 1)) / max_n   # add-one smoothing
    bp = 1.0 if len(c) > len(r) else math.exp(1 - len(r) / len(c))
    return bp * math.exp(log_p)


if __name__ == "__main__":
    ref = "Refunds are issued within 5 to 10 business days."
    for cand in [ref, "Refunds arrive in 5 to 10 business days.", "Contact support for help."]:
        print(f"{cand:<45} ROUGE-1={rouge_n(cand, ref):.2f} ROUGE-L={rouge_l(cand, ref):.2f} BLEU={bleu(cand, ref):.2f}")
