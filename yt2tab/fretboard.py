"""Choose string and fret for each note with a beam-search Viterbi solver."""

from __future__ import annotations

from functools import lru_cache
from typing import Callable

from .models import PlacedNote, QuantizedNote

Progress = Callable[[str], None]


def _noop(msg: str) -> None:
    pass


class FretboardSolver:
    def __init__(
        self,
        tuning: list[int],
        capo: int = 0,
        max_fret: int = 22,
        max_span: int = 4,
        beam_width: int = 24,
        max_combos_per_frame: int = 16,
    ):
        self.tuning = list(tuning)
        self.capo = int(capo)
        self.open_pitches = [t + self.capo for t in self.tuning]
        self.n_strings = len(tuning)
        self.max_fret = int(max_fret)
        self.max_span = int(max_span)
        self.beam_width = int(beam_width)
        self.max_combos_per_frame = int(max_combos_per_frame)

    def candidates(self, pitch: int) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        for s, open_pitch in enumerate(self.open_pitches):
            fret = pitch - open_pitch
            if 0 <= fret <= self.max_fret:
                out.append((s, fret))
        return out

    @lru_cache(maxsize=4096)
    def placements(self, pitches: tuple[int, ...]) -> tuple[tuple[tuple[int, int], ...], ...]:
        """All playable (string, fret) assignments for one chord/onset."""
        pitch_list = list(pitches)
        per_note = [self.candidates(p) for p in pitch_list]
        if any(not c for c in per_note):
            # Unplayable note: drop the pitches that have no position.
            keep = [i for i, c in enumerate(per_note) if c]
            pitch_list = [pitch_list[i] for i in keep]
            per_note = [per_note[i] for i in keep]
        if not pitch_list:
            return tuple()

        results: list[tuple[float, tuple[tuple[int, int], ...]]] = []
        used = [False] * self.n_strings
        chosen: list[tuple[int, int]] = []

        # Try high strings/low frets first so the best candidates are found early.
        order = [sorted(c, key=lambda sf: (sf[1] > 0, sf[1], -sf[0])) for c in per_note]

        def local_cost() -> float:
            frets = [f for _, f in chosen if f > 0]
            open_count = sum(1 for _, f in chosen if f == 0)
            if frets:
                span = max(frets) - min(frets)
                mean_fret = sum(frets) / len(frets)
            else:
                span = 0
                mean_fret = 0.0
            cost = span * 0.45 + mean_fret * 0.08 - 0.35 * open_count
            # Slight penalty for notes that sit far apart on the neck spatially.
            if len(chosen) > 1 and frets:
                cost += 0.02 * (max(frets) - min(frets)) ** 2
            return cost

        def dfs(index: int) -> None:
            if len(results) > 4000 and index == len(order) - 1:
                return
            if index == len(order):
                frets = [f for _, f in chosen if f > 0]
                if frets and max(frets) - min(frets) > self.max_span:
                    return
                results.append((local_cost(), tuple(chosen)))
                return
            for s, fret in order[index]:
                if used[s]:
                    continue
                # Early span prune.
                if fret > 0:
                    frets = [f for _, f in chosen if f > 0] + [fret]
                    if max(frets) - min(frets) > self.max_span:
                        continue
                used[s] = True
                chosen.append((s, fret))
                dfs(index + 1)
                chosen.pop()
                used[s] = False

        dfs(0)
        if not results:
            # No combination fits the span limit: relax by dropping the span rule.
            results = []
            dfs_relaxed(per_note, results, used, chosen)
        results.sort(key=lambda item: item[0])
        # Keep the best combos, and dedupe by assignment.
        seen: set[tuple[tuple[int, int], ...]] = set()
        out: list[tuple[tuple[int, int], ...]] = []
        for _, combo in results:
            if combo in seen:
                continue
            seen.add(combo)
            out.append(combo)
            if len(out) >= self.max_combos_per_frame:
                break
        return tuple(out)

    @staticmethod
    def _hand_position(combo: tuple[tuple[int, int], ...]) -> float | None:
        frets = [f for _, f in combo if f > 0]
        if not frets:
            return None  # all open strings: keep the previous hand position
        return sum(frets) / len(frets)

    def solve(
        self,
        frames: dict[int, list[QuantizedNote]],
        progress: Progress = _noop,
    ) -> dict[int, list[PlacedNote]]:
        if not frames:
            return {}
        activity = 1.0
        beams: list[tuple[float, object, list[PlacedNote]]] = [(0.0, None, [])]
        # Each beam entry: (cost, (slot, combo, hand_pos, prev_node), placed_notes)
        for slot in sorted(frames):
            frame = list(frames[slot])
            pitches = tuple(q.pitch for q in frame)
            combos = self.placements(pitches)
            if not combos:
                continue
            # Match placement combos back to notes by pitch; candidates are per pitch.
            # Rebundle using per-pitch candidate mapping so dropped notes are excluded.
            expanded: list[tuple[tuple[tuple[int, int], ...], list[QuantizedNote]]] = []
            for combo in combos:
                notes_for_combo: list[QuantizedNote] = []
                used_s: set[int] = set()
                ok = True
                for q in frame:
                    for (s, fret) in self.candidates(q.pitch):
                        if (s, fret) in combo and s not in used_s:
                            used_s.add(s)
                            notes_for_combo.append(q)
                            break
                    else:
                        # Pitch not represented in this combo (dropped as unplayable).
                        continue
                if len(notes_for_combo) == len(combo):
                    expanded.append((combo, notes_for_combo))
            if not expanded:
                continue

            new_beams: list[tuple[float, tuple, list[PlacedNote]]] = []
            for combo, notes_for_combo in expanded:
                pos = self._hand_position(combo)
                fretted = [f for _, f in combo if f > 0]
                local = 0.0
                if fretted:
                    local += (max(fretted) - min(fretted)) * 0.45
                    local += (sum(fretted) / len(fretted)) * 0.08
                local -= 0.35 * sum(1 for _, f in combo if f == 0)
                local += 0.02 * (len(notes_for_combo) - 1) ** 2

                best_total = None
                best_prev = None
                best_pos = pos
                for prev_cost, prev_node, _ in beams:
                    prev_pos = prev_node[2] if prev_node is not None else 0.0
                    prev_slot = prev_node[0] if prev_node is not None else slot - 1
                    eff_pos = prev_pos if pos is None else pos
                    gap = max(1, slot - prev_slot)
                    # Hand can move more freely when there is a long rest before this chord.
                    move_weight = 1.15 / (1.0 + 0.35 * (gap - 1))
                    total = prev_cost + local + abs(eff_pos - prev_pos) * move_weight
                    if best_total is None or total < best_total:
                        best_total = total
                        best_prev = prev_node
                        best_pos = eff_pos
                placed = [
                    PlacedNote(string=s, fret=f, pitch=q.pitch, velocity=q.velocity, dur_slots=q.dur_slots)
                    for (s, f), q in zip(combo, notes_for_combo)
                ]
                node = (slot, combo, best_pos, best_prev)
                new_beams.append((float(best_total), node, placed))

            new_beams.sort(key=lambda item: item[0])
            beams = new_beams[: self.beam_width]

        if not beams:
            return {}
        # Backtrack from the best final beam.
        best_cost, best_node, placed = min(beams, key=lambda item: item[0])
        result: dict[int, list[PlacedNote]] = {}
        chain = []
        node = best_node
        while node is not None:
            chain.append(node)
            node = node[3]
        # Rebuild placed notes per slot by backtracking combo + original frames.
        for node in reversed(chain):
            slot, combo, _, _ = node
            frame = frames[slot]
            notes_for_combo: list[QuantizedNote] = []
            used_s: set[int] = set()
            for q in frame:
                for (s, fret) in self.candidates(q.pitch):
                    if (s, fret) in combo and s not in used_s:
                        used_s.add(s)
                        notes_for_combo.append(q)
                        break
            result[slot] = [
                PlacedNote(string=s, fret=f, pitch=q.pitch, velocity=q.velocity, dur_slots=q.dur_slots)
                for (s, f), q in zip(combo, notes_for_combo)
            ]
        progress(f"fretting: placed {sum(len(v) for v in result.values())} notes")
        return result


def _dfs_relaxed(per_note, results, used, chosen):
    """Fallback enumeration without the hand-span constraint."""
    order = [sorted(c, key=lambda sf: (sf[1] > 0, sf[1], -sf[0])) for c in per_note]
    chosen = list(chosen)

    def rec(index: int) -> None:
        if len(results) > 4000:
            return
        if index == len(order):
            results.append((0.0, tuple(chosen)))
            return
        for s, fret in order[index]:
            if used[s]:
                continue
            used[s] = True
            chosen.append((s, fret))
            rec(index + 1)
            chosen.pop()
            used[s] = False

    rec(0)


def assign_frets(
    frames: dict[int, list[QuantizedNote]],
    tuning: list[int],
    capo: int = 0,
    max_fret: int = 22,
    max_span: int = 4,
    progress: Progress = _noop,
) -> dict[int, list[PlacedNote]]:
    solver = FretboardSolver(
        tuning=tuning, capo=capo, max_fret=max_fret, max_span=max_span
    )
    return solver.solve(frames, progress=progress)
