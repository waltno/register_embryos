"""Uniform re-linking of 2d+link masks: merge labels that 2d+link left split across adjacent z-bins.

2d+link joins a label to the one beneath it only when IoU >= 0.25; a nucleus whose footprint shifts or changes
size between bins can stay split and is then counted twice.  Two DIFFERENT labels in adjacent bins whose overlap
covers >= ``min_overlap`` of the smaller footprint are merged (union-find, so chains merge too).  Applied to every
embryo with the same threshold; the merge table is returned for the record.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def relink(masks: np.ndarray, min_overlap: float = 0.5) -> Tuple[np.ndarray, Dict[str, int]]:
    ids = np.unique(masks[masks > 0])
    parent = {int(i): int(i) for i in ids}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    pairs = 0
    for z in range(masks.shape[0] - 1):
        a, b = masks[z].ravel(), masks[z + 1].ravel()
        both = (a > 0) & (b > 0) & (a != b)
        if not both.any():
            continue
        la_ids, la_n = np.unique(a[a > 0], return_counts=True)
        lb_ids, lb_n = np.unique(b[b > 0], return_counts=True)
        sa, sb = dict(zip(la_ids.tolist(), la_n.tolist())), dict(zip(lb_ids.tolist(), lb_n.tolist()))
        pr, cnt = np.unique(np.stack([a[both], b[both]]), axis=1, return_counts=True)
        for (la, lb), c in zip(pr.T.tolist(), cnt.tolist()):
            if c / min(sa[la], sb[lb]) >= min_overlap:
                pairs += 1
                ra, rb = find(la), find(lb)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    lut = np.zeros(int(ids.max()) + 1 if ids.size else 1, dtype=masks.dtype)
    roots = sorted({find(i) for i in parent})
    new_id = {r: k + 1 for k, r in enumerate(roots)}
    for i in parent:
        lut[i] = new_id[find(i)]
    out = lut[masks]
    return out, {"n_before": int(ids.size), "n_pairs": pairs, "n_after": len(roots)}
