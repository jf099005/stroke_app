"""Rotate, then average: the DiffLocks strand-latent blend (strokeapp.latent) with both strands turned to one common root
direction before the weighted sum, so that different directions no longer cancel or shorten in it.

The latent describes a strand in its root's tangent frame, direction and shape mixed: the average of two directions is a
strand of neither. ../NCKU_3D_hair_reconstruction/experiments/latent_rotation/REPORT.md: rotating a latent is close to an
affine map (1.5-2.3 mm error at 30 deg), but with the 3D strands at hand, rotating them and encoding again is exact up to
the VAE (0.2 mm); a rotation has to be the strand's own (local frame), not one of the world. So, per strand:

    1. other   the other hair's latent at the root texel (as the plain blend) decoded at the own root -> Y; own strand X
    2. angle   azimuth of X, Y (root -> REACH along it) in the root's tangent plane; turns are about the scalp normal only
               (the shorter way in 3D would lift opposite strands off the head)
    3. target  one azimuth t for both:
                 mean  X's + w * (Y's - X's)
                 flow  V + (1 - w) dev_X + w dev_Y: V = the seam-smoothed field at the root cell (strokeapp.seamflow),
                       dev_h = the strand's deviation from its own hair's field there (the variation in a cell stays).
                       Also turns the strands with w = 0 in the band (own hair only, no VAE); without a field: mean
    4. blend   X turned by a = t - X's, Y by b = t - Y's, encoded; z = (1 - w) z_X' + w z_Y'; decoded
    5. bend    psi = (1 - w) a + w b is what the pair was turned by in total (0 for mean). Turned rigidly, a long strand's
               tip would swing far around the root; so beyond REACH the turn psi fades out until `bend` m along the strand
               (from there on every segment has its old direction again). bend = None: rigid. |psi| <= MAX_TURN (flow)
"""
from __future__ import annotations

import numpy as np

from strokeapp.strandspace import REACH, _rotate, growth

SPACES = {"align_mean": "mean", "align_flow": "flow"}     # names in strandspace.SPACES -> target
BEND = 0.08                      # m
MAX_TURN = None                  # rad, flow: cut the pair's common turn psi to this. Off: 45 deg left strands stopped half way, across the face (LOG [33])
MIN_TURN = np.deg2rad(0.5)       # smaller turns of a strand with w = 0 are skipped


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def azimuth(P, frame):
    """angle of the root direction in the tangent plane, from the row to the col direction (frame (S, 3, 3): row, col, normal)"""
    d = np.einsum("sji,sj->si", frame, growth(P))
    return np.arctan2(d[:, 1], d[:, 0])


def turns(ax, ay, w, field=None):
    """(a, b): the turns of X, Y to the common azimuth. field: None (mean) or (V, fx, fy, ok): azimuths (S,) of the smoothed
    field and of both hairs' own fields at the root cell; not ok -> mean"""
    d = wrap(ay - ax)
    a = w * d
    if field is not None:
        V, fx, fy, ok = field
        dx, dy = wrap(ax - fx), wrap(ay - fy)
        t = V + dx + w * wrap(dy - dx)
        a = np.where(ok, wrap(t - ax), a)
    return a, a - d                                          # (not wrapped: a and b turn the same way round, psi stays between them)


def turn(P, n, ang, bend=None, reach=REACH):
    """P (S, N, 3) turned about n (S, 3) at the root by ang (S,); bend: only up to there along the strand, fading from reach"""
    if bend is None:
        return P[:, :1] + _rotate(P - P[:, :1], n[:, None], ang[:, None])
    v = np.diff(P, axis=1)
    L = np.linalg.norm(v, axis=-1)
    s = np.cumsum(L, 1) - L / 2
    f = 0.5 + 0.5 * np.cos(np.pi * np.clip((s - reach) / (bend - reach), 0, 1))
    v = _rotate(v, n[:, None], f * ang[:, None])
    return np.concatenate([P[:, :1], P[:, :1] + np.cumsum(v, 1)], 1)


def fade(P, n, psi, bend, reach=REACH):
    """undo the turn psi away from the root: segments beyond `bend` turned back by all of it (None: P)"""
    if bend is None:
        return P
    return turn(turn(P, n, -psi), n, psi, bend, reach)
