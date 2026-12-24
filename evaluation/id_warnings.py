"""Experiment: can the tracker tell when an ID is about to be wrong?

    python -m evaluation.id_warnings

A warning is raised when a new ID appears near a lost track, or when an ID returns after
being hidden. It never changes an ID. We set the pass mark before running this: with camera
motion on, at least half the warnings correct AND at least half the real switches caught.
Uses 05, 09 and 10 only. The first attempt used position and time. The second adds clothing
colour. Both failed, so the product does not show warnings.
"""

import itertools

import numpy as np

from .id_switches import find_switches
from .mot import Sequence, load_config

SEQUENCES = ["MOT17-05-FRCNN", "MOT17-09-FRCNN", "MOT17-10-FRCNN"]
GRID = [dict(zip(("near", "size", "max_lost", "edge", "hidden", "alike"), v)) for v in itertools.product(
    (0.25, 0.5, 1, 1.5, 2, 3),    # new ID within this many heights of a lost track
    (1.2, 1.5, 2, 9),             # and at most this many times taller or shorter
    (0.5, 1, 2, 5),               # and lost for at most this many seconds
    (-9, 0, 0.5),                 # and at least this many widths from the picture's side
    (None, 0.3, 0.5, 1, 2),       # or: an ID returned after this many seconds hidden
    (0, 0.5, 0.6, 0.7, 0.8),      # and the clothing colours agree at least this much
)]


def middle(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def events(seq, colour):
    """Every moment that could raise a warning, with the real switches it would explain."""
    switches, frames = find_switches(seq, load_config(camera_motion=True, appearance=colour))
    window, seen, out, looks = int(0.5 * seq.fps), set(), [], {}
    for f in range(1, seq.length + 1):
        shown = frames[f]["out"]
        before = {p["id"]: p for p in frames[f]["predicted"] if p["id"] is not None}
        for i, box in shown.items():
            real = {n for n, s in enumerate(switches) if s["new"] == i and abs(f - s["frame"]) <= window}
            height = box[3] - box[1]
            if i not in seen:
                lost = []
                for j, p in before.items():
                    if j not in shown:
                        other = p["box"][3] - p["box"][1]
                        alike = float(looks[j] @ frames[f]["looks"][i]) if colour else 1.0
                        lost.append((np.linalg.norm(middle(box) - middle(p["box"])) / height,
                                     max(height / other, other / height), p["lost_s"], alike))
                edge = min(box[0], seq.size[0] - box[2]) / (box[2] - box[0])
                out.append({"new": True, "lost": lost, "edge": edge, "real": real})
            elif i in before and before[i]["lost_s"] > 0:
                out.append({"new": False, "hidden": before[i]["lost_s"], "real": real})
            seen.add(i)
        looks.update(frames[f]["looks"])
    return out, len(switches)


def raised(e, near, size, max_lost, edge, hidden, alike):
    if e["new"]:
        return e["edge"] >= edge and any(
            d < near and r < size and t <= max_lost and a >= alike for d, r, t, a in e["lost"])
    return hidden is not None and e["hidden"] >= hidden


def count(data, rule):
    """[warnings, correct warnings, switches caught, switches]"""
    total = np.zeros(4, int)
    for found, switches in data:
        hits = [e["real"] for e in found if raised(e, **rule)]
        total += [len(hits), sum(map(bool, hits)), len(set().union(*hits)), switches]
    return total


def rates(c):
    return c[1] / max(c[0], 1), c[2] / max(c[3], 1)


def show(name, c):
    correct, caught = rates(c)
    print(f"{name:34} {c[1]:3} of {c[0]:3} warnings correct ({correct:.0%}), "
          f"{c[2]:3} of {c[3]:3} switches caught ({caught:.0%})")


def attempt(colour):
    print("\nWith clothing colour" if colour else "Position and time only")
    data = [events(Sequence(n), colour) for n in SEQUENCES]
    grid = GRID if colour else [g for g in GRID if g["alike"] == 0]
    pick = lambda d: max(grid, key=lambda rule: min(rates(count(d, rule))))
    best = pick(data)
    print("best rule:", best)
    show("fitted to all three", count(data, best))
    held_out = np.zeros(4, int)
    for n, name in enumerate(SEQUENCES):
        c = count([data[n]], pick(data[:n] + data[n + 1:]))
        show(f"  {name[:8]}, fitted to the others", c)
        held_out += c
    show("held out, together", held_out)
    print("pass" if min(rates(held_out)) >= 0.5 else "fail")


def main():
    attempt(colour=False)
    attempt(colour=True)


if __name__ == "__main__":
    main()
