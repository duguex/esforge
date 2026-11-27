#!/usr/bin/env python3
"""Calibration metrics: AUC (Mann-Whitney with ties), ECE (10 bins)."""
from collections import defaultdict


def auc(pairs):
    pos = [p for p, t in pairs if t]
    neg = [p for p, t in pairs if not t]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def ece(pairs, bins=10):
    if not pairs:
        return None
    buckets = defaultdict(list)
    for p, t in pairs:
        buckets[min(int(p * bins), bins - 1)].append((p, t))
    total = len(pairs)
    return sum(len(items) / total * abs(sum(p for p, _ in items) / len(items) - sum(t for _, t in items) / len(items))
               for items in buckets.values())
