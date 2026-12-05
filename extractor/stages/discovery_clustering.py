"""Unsupervised episode clustering. Each view contains unit speaker embeddings."""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np


def unit(vector):
    norm = np.linalg.norm(vector)
    return vector / max(float(norm), 1e-12)


def informative_views(vectors, anchors):
    """Detect flat optional views on a bounded, evenly spaced sample of anchor turns."""
    active = [True, True]
    for channel in (2, 3):
        values = [vectors[i][channel] for i in anchors if vectors[i][channel] is not None]
        if len(values) < 3:
            active.append(False)
            continue
        sample = np.stack([values[i] for i in np.linspace(0, len(values) - 1, min(192, len(values)), dtype=int)])
        similarities = (sample @ sample.T)[np.triu_indices(len(sample), 1)]
        low, high = np.percentile(similarities, [5, 95])
        active.append(high - low >= 0.18)
    return [tuple(v if enabled else None for v, enabled in zip(row, active)) for row in vectors]


def similarities(left, right):
    return tuple(float(a @ b) if a is not None and b is not None else None
                 for a, b in zip(left, right))


def affinity(scores):
    p, s, ac, va = scores
    if ac is not None and va is not None:
        return 0.16*p + 0.20*s + 0.34*ac + 0.30*va
    if ac is not None:
        return 0.40*p + 0.35*s + 0.25*ac
    if va is not None:
        return 0.32*p + 0.33*s + 0.35*va
    return 0.55*p + 0.45*s


@dataclass
class _DiscoveryGroup:
    cluster_id: int
    member_ids: list[int]
    sums: tuple
    counts: tuple
    means: tuple
    centers: tuple
    cohesion: tuple

    @classmethod
    def from_members(cls, cluster_id, member_ids, vectors):
        ids = sorted(member_ids)
        # Three-channel vectors are also used by older in-memory callers.
        rows = [(*vectors[i], None) if len(vectors[i]) == 3 else vectors[i] for i in ids]
        totals, counts = [], []
        for column in zip(*rows):
            valid = [v for v in column if v is not None]
            totals.append(np.sum(valid, axis=0) if valid else None)
            counts.append(len(valid))
        return cls.from_sums(cluster_id, ids, totals, counts)

    @classmethod
    def from_sums(cls, cluster_id, ids, sums, counts):
        means = tuple(v / n if n else None for v, n in zip(sums, counts))
        centers = tuple(unit(v) if v is not None else None for v in sums)
        # Mean off-diagonal dot product of all unit members, without a pair matrix.
        cohesion = tuple((float(v @ v) - n) / (n * (n - 1)) if n > 1 else 1.0
                         for v, n in zip(sums, counts))
        return cls(cluster_id, ids, tuple(sums), tuple(counts), means, centers, cohesion)

    def join(self, other):
        sums = [a if b is None else b if a is None else a + b for a, b in zip(self.sums, other.sums)]
        return self.from_sums(min(self.cluster_id, other.cluster_id), sorted(self.member_ids + other.member_ids),
                              sums, [a + b for a, b in zip(self.counts, other.counts)])

    @property
    def p_cent(self):
        return self.centers[0]

    @property
    def s_cent(self):
        return self.centers[1]

    def leave_one_out(self, vector):
        return tuple(center if v is None else unit(total - v) if count > 1 else None
                     for v, total, count, center in zip(vector, self.sums, self.counts, self.centers))

    def merge_score(self, other, *, anchor=False):
        # The dot product of arithmetic means equals average linkage. The dot
        # product of unit means divides it by both concentrations r_A * r_B.
        centers = similarities(self.centers, other.centers)
        p, s, ac, va = centers
        if anchor:
            if p < 0.40 or s < 0.26 or (ac is not None and ac < 0.29) or (va is not None and va < 0.17):
                return None
            linkage = similarities(self.means, other.means)
            if len(self.member_ids) + len(other.member_ids) > 2:
                # A bridge cannot connect two tight modes via a single neighbor.
                weak = [v is not None and v < 0.55 * min(a, b)
                        for v, a, b in zip(linkage, self.cohesion, other.cohesion)]
                # In dual-view mode let the other voice encoder corroborate a
                # noisy CAM++ tail; the secondary centroid floor still applies.
                if (all(weak[:2]) if ac is None and va is None else any(weak[1:])):
                    return None
            score = affinity(linkage)
            floor = 0.38 if ac is not None and va is not None else 0.51 if ac is None and va is None else 0.46
        else:
            score = affinity(centers)
            if ac is not None and va is not None:
                if p < 0.48 or s < 0.42 or ac < 0.57 or va < 0.39:
                    return None
                floor = 0.61
            else:
                if p < 0.78 or s < 0.75:
                    return None
                # Two established cores need independent CAM++ support when the
                # specialist views are absent; ERes2Net alone can collapse voices.
                if ac is None and va is None and min(len(self.member_ids), len(other.member_ids)) >= 4:
                    if p < 0.83 or s < 0.80:
                        return None
                if ac is not None and ac < (0.58 if p >= 0.84 and s >= 0.80 else 0.62):
                    return None
                if va is not None and va < 0.44:
                    return None
                floor = 0.78 if ac is None and va is None else 0.75
        return score if score >= floor else None


def agglomerate(groups, *, anchor=False):
    """Pop the strongest admissible edge. Recompute all edges incident to a merge."""
    live = dict(enumerate(groups))
    edges = []

    def consider(i, j):
        score = live[i].merge_score(live[j], anchor=anchor)
        if score is not None:
            heapq.heappush(edges, (-score, i, j))

    for j in live:
        for i in range(j):
            consider(i, j)
    new_id = len(live)
    while edges:
        _, i, j = heapq.heappop(edges)
        if i not in live or j not in live:
            continue
        combined = live.pop(i).join(live.pop(j))
        live[new_id] = combined
        for i in live:
            if i != new_id:
                consider(i, new_id)
        new_id += 1
    return sorted(live.values(), key=lambda g: g.cluster_id)


def attachment_ok(scores):
    p, s, ac, va = scores
    if ac is not None and va is not None:
        return p >= 0.36 and s >= 0.27 and ac >= 0.33 and va >= 0.20 and affinity(scores) >= 0.44
    return (p >= 0.58 and s >= 0.44 and (ac is None or ac >= 0.34)
            and (va is None or va >= 0.24) and affinity(scores) >= 0.55)


def ranked_matches(vector, groups):
    matches = []
    for g in groups:
        channels = similarities(vector, g.centers)
        matches.append((affinity(channels), g.cluster_id, channels))
    matches.sort(key=lambda t: (-t[0], t[1]))
    return matches


def attach_loose(vector, majors):
    matches = ranked_matches(vector, majors)
    if not matches:
        return None
    score, dest, channels = matches[0]
    margin = score - matches[1][0] if len(matches) > 1 else float("inf")
    if margin >= 0.055 and attachment_ok(channels):
        return dest
    # For lower absolute scores require a larger margin, three independent
    # channel wins and no substantial disagreement from the fourth channel.
    if (len(matches) > 1 and margin >= 0.08 and score >= 0.41
            and all(v is not None and v >= f for v, f in zip(channels, (0.50, 0.34, 0.38, 0.25)))):
        leads = [a - max((rival[k] for _, _, rival in matches[1:] if rival[k] is not None), default=-1)
                 for k, a in enumerate(channels)]
        if min(leads) >= -0.05 and sum(lead >= 0 for lead in leads) >= 3:
            return dest
    return None


def consolidate_fragments(groups):
    """Recover small, expressive subclusters with competing-identity evidence."""
    groups = list(groups)
    while True:
        best = None
        cores = [g for g in groups if len(g.member_ids) >= 3]
        for fragment in cores:
            if len(fragment.member_ids) > 6 or any(v is None for v in fragment.centers):
                continue
            matches = ranked_matches(fragment.centers, (g for g in cores if g is not fragment))
            if not matches:
                continue
            score, parent_id, channels = matches[0]
            if any(v is None or v < f for v, f in zip(channels, (0.66, 0.49, 0.50, 0.40))):
                continue
            if score >= 0.55 and (len(matches) == 1 or score - matches[1][0] >= 0.04):
                candidate = (score, fragment.cluster_id, parent_id)
                if best is None or candidate > best:
                    best = candidate
        if best is None:
            return groups
        _, left_id, right_id = best
        pair = [g for g in groups if g.cluster_id in (left_id, right_id)]
        groups = [g for g in groups if g.cluster_id not in (left_id, right_id)]
        groups.append(pair[0].join(pair[1]))


def reassign_outliers(groups, vectors, major, loose):
    """Evaluate a frozen snapshot. A probe never contributes to its own centroid."""
    if not major:
        return groups
    major_ids = {g.cluster_id for g in major}
    members = {g.cluster_id: [] for g in groups}
    for g in groups:
        if g.cluster_id not in major_ids:
            members[g.cluster_id].extend(g.member_ids)
            continue
        for i in g.member_ids:
            v = tuple(vectors[i])
            if len(v) == 3:
                v += (None,)
            if len(g.member_ids) == 1:
                members[g.cluster_id].append(i)
                continue
            own = similarities(v, g.leave_one_out(v))
            alt = ranked_matches(v, (other for other in major if other is not g))
            own_score = affinity(own)
            if alt:
                score, dest, channels = alt[0]
                if (attachment_ok(channels) and score - max(own_score, alt[1][0] if len(alt) > 1 else -1) >= 0.055
                        and all(a >= b - 0.10 for a, b in zip(channels, own) if a is not None and b is not None)):
                    members[dest].append(i)
                    continue
            if loose is not None and len(g.member_ids) >= 3 and not attachment_ok(own):
                isolated_floor = 0.34 if own[2] is not None and own[3] is not None else 0.43
                if (alt and own_score - alt[0][0] < 0.04) or (not alt and own_score < isolated_floor):
                    loose.append(i)
                    continue
            members[g.cluster_id].append(i)
    return [_DiscoveryGroup.from_members(cid, ids, vectors) for cid, ids in members.items() if ids]


def major_support(count, seconds, adaptive, min_turns, min_seconds):
    if adaptive <= 0:
        return count >= min_turns or seconds >= min_seconds
    return ((count >= 3 and seconds >= 5.0 * adaptive)
            or (count >= 2 and seconds >= 7.5 * adaptive)
            or (count == 1 and adaptive < 1 and seconds >= 2.5 / (1 - adaptive)))


def seed_indexes(spans, scores):
    return tuple(sorted(range(len(spans)), key=lambda i: (
        1.5 <= spans[i].duration <= 6.0, scores[i], min(spans[i].duration, 6.0)
    ), reverse=True)[:3])

