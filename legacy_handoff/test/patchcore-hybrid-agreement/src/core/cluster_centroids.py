"""Bounded-memory Lloyd and e-means-style fitting for normal patch features."""

from math import cos, log2, pi

import torch


def assign(rows, centers):
    # The row norm is constant across centers.
    distances = centers.square().sum(1).expand(len(rows), -1).clone()
    return distances.addmm_(rows, centers.T, alpha=-2).argmin(1)


def aggregate(rows, labels, count):
    sums = rows.new_zeros(count, rows.shape[1])
    sums.index_add_(0, labels, rows)
    return sums, torch.bincount(labels, minlength=count).to(rows.dtype)


def full_update(rows, centers):
    count = len(centers)
    sums = torch.zeros_like(centers)
    hits = rows.new_zeros(count)
    for batch in rows.split(1024):
        part, sizes = aggregate(batch, assign(batch, centers), count)
        sums.add_(part)
        hits.add_(sizes)
    return torch.where(hits[:, None] > 0, sums / hits[:, None].clamp_min(1), centers)


def revive(sums, hits, sign):
    dead = (hits < .1 * hits.mean()).nonzero().flatten()
    if dead.numel() == 0:
        return
    donors = hits.argsort(descending=True, stable=True)[:len(dead)]
    donors = donors[hits[donors] > hits.mean()]
    dead = dead[:len(donors)]
    halves = hits[donors] * .5
    centers = sums[donors] * .5
    hits[dead], hits[donors] = halves, halves
    sums[dead] = centers * (1 + sign)
    sums[donors] = centers * (1 - sign)


def fit_centroids(rows, count, seed, *, ema, epochs=3):
    if count < 1 or count > len(rows) or epochs < 1:
        raise ValueError('Invalid center count or epoch count')
    rng = torch.Generator(device=rows.device).manual_seed(seed)
    centers = rows[torch.randperm(len(rows), device=rows.device, generator=rng)[:count]]
    if not ema:
        for _ in range(epochs + 1):
            centers = full_update(rows, centers)
        return centers

    # Paper scale laws and cosine schedule. The final full pass refines the centroids.
    start = min(.824 * count ** -.46 * len(rows) ** .90 * epochs ** -.45 * 1024 ** -.11, 1.)
    batch = min(len(rows), 2 ** max(0, round(log2(.035 * count ** .13 * len(rows) ** .88 * epochs ** .81))))
    total = epochs * ((len(rows) + batch - 1) // batch)
    hits = rows.new_full((count,), 1e-10)
    sums = centers * hits[:, None]
    sign = (torch.arange(rows.shape[1], device=rows.device) % 2 * 2 - 1) / 128
    step = 0
    for _ in range(epochs):
        order = torch.randperm(len(rows), device=rows.device, generator=rng)
        for indices in order.split(batch):
            block = rows[indices]
            centers = sums / hits[:, None].clamp_min(1e-30)
            part, sizes = aggregate(block, assign(block, centers), count)
            alpha = start * (.1 + .45 * (1 + cos(pi * step / max(total - 1, 1))))
            # Keep a seed centroid available if the first update assigns it no rows.
            decay = max(1 - alpha, 1e-7)
            sums.mul_(decay).add_(part)
            hits.mul_(decay).add_(sizes)
            step += 1
            if step % 5 == 0:
                revive(sums, hits, sign)
    centers = sums / hits[:, None].clamp_min(1e-30)
    return full_update(rows, centers)
