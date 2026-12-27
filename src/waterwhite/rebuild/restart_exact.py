"""The exact-rerun restart (plan 4.3, F7; docs/interfaces.md section 7.3 "restarts",
docs/rebuild.md section 4).

For a run that has a stale segment, the first step at which the corrected data order
differs from the historical one, found by building the corrected order and comparing
the two. Where the corrected order cannot be built (the run record lacks a setting, a
shard of the corrected mixture is not registered or not readable, the join is not
verified for the run's release), the phase start is stated as an assumption and the
entry says that no step comparison is possible (F7).

A segment on a mixture that may change and for which no corrected mixture is named (no
successor is registered, the mixture reads the fourth word, or it is unresolved) cannot
be compared. It counts as a segment that may differ: ``verify`` never names a later one
past it.

Whether a run record holds every setting a replay needs is the check of
``replay_check``, which the report asks as well: a run that fails it is given the
phase start without the replay being tried, and the report states the same restart
for it (docs/interfaces.md 7.1).
"""

from __future__ import annotations

from collections.abc import Mapping

from .. import vocabulary as v
from ..errors import IntegrityFault, WaterwhiteError
from . import replay_check, verify_caches


# The actions of a mixture after which a run on it may read another data order.
_MAY_CHANGE = (v.ACTION_REWRITE, v.ACTION_CLEAN_PLACE_NOT_STATED, v.UNRESOLVED)


def _phase_start_basis(action: str | None) -> str:
    """The basis of a phase start, by the action of the mixture of the segment it is."""
    if action == v.UNRESOLVED:
        return v.RESTART_BASIS_UNRESOLVED_MIXTURE
    return v.RESTART_BASIS_PHASE_START


def _reads(trace) -> tuple:
    """What a step read: for each sample, its place in the step and its rows."""
    return tuple(
        (sample.sample_pos, sample.rank,
         tuple((row.shard_position, row.ordinal, row.token_start, row.token_end) for row in sample.rows))
        for sample in trace.samples)


def _first_difference(store, segment, corrected_instance: str) -> int | None:
    """The first step of the segment whose reads differ between the registered
    traces and the traces of the corrected order, or None when none does. The steps
    are walked in order, and a step that either side holds no trace for ends the
    walk: nothing after it can be compared. Raises ``LookupError`` with the reason
    where the corrected order cannot be built or a step cannot be compared."""
    corrected = {trace.step: trace
                 for trace in verify_caches.corrected_traces(store, segment, corrected_instance).traces}
    for item in sorted(segment.steps, key=lambda registered: registered.step):
        held = store.step_trace(segment.name, item.step)
        found = corrected.get(item.step)
        if held is None or found is None:
            raise LookupError(f"step {item.step} has no trace on one of the two sides")
        if _reads(found) != _reads(held):
            return item.step
    return None


def _compared(store, may_differ: list[dict]) -> tuple[str, int | None, bool]:
    """(the segment, the step, True) of the first difference over the segments of a run
    that may differ, in their order; the first of them and no step where none differs.
    (the segment, None, False) at the first segment that cannot be compared because it
    has no corrected mixture: nothing after it can be said."""
    for entry in may_differ:
        if not entry["stale"]:
            return entry["segment"], None, False
        segment = store.segment(entry["segment"])
        corrected = store.resolve(entry["corrected_mixture"])
        if segment is None or corrected is None:
            raise LookupError("the segment or its corrected mixture is not registered")
        step = _first_difference(store, segment, corrected.instance_id)
        if step is not None:
            return segment.name, step, True
    return may_differ[0]["segment"], None, True


def _uncompared(store, mixtures: Mapping, item: dict) -> bool:
    """Whether a ``caches`` entry is of a segment whose mixture may change while no
    corrected mixture is named for it, so that it reads neither stale nor not stale."""
    if item.get("stale") is not None:
        return False
    segment = store.segment(item["segment"])
    if segment is None:
        return False
    return mixtures.get(segment.mixture_instance_id, {}).get("action") in _MAY_CHANGE


def exact_rerun_restarts(store, report: Mapping, caches: list[dict]) -> list[dict]:
    """The ``restarts`` entries of the verification, one per run that has a stale
    segment, in the order the runs first appear in ``caches``."""
    entries = []
    mixtures = verify_caches.mixture_entries(store, report)
    for run in dict.fromkeys(item["run"] for item in caches if item.get("stale")):
        order = {name: place for place, name in enumerate(store.segments(run))}
        may_differ = sorted(
            (item for item in caches if item["run"] == run
             and (item.get("stale") or _uncompared(store, mixtures, item))),
            key=lambda item: order.get(item["segment"], len(order)))
        fallback = may_differ[0]["segment"]
        held = [store.segment(item["segment"]) for item in may_differ]
        if replay_check.replayable(held) and all(
                item.get("rebuilt") for item in may_differ if item["stale"]):
            try:
                segment, step, compared = _compared(store, may_differ)
            except IntegrityFault:
                raise
            except (LookupError, WaterwhiteError, ValueError, OSError):
                pass  # the corrected order cannot be built: F7's fallback below
            else:
                if compared:
                    entries.append({"run": run, "segment": segment, "step": step,
                                    "basis": v.RESTART_BASIS_ORDER_DIFFERS,
                                    "step_comparison": v.STEP_COMPARISON_MADE})
                    continue
                fallback = segment
        segment, step = replay_check.phase_start(store, fallback)
        mixture = mixtures.get(store.segment(segment).mixture_instance_id, {})
        entries.append({"run": run, "segment": segment, "step": step,
                        "basis": _phase_start_basis(mixture.get("action")),
                        "step_comparison": v.STEP_COMPARISON_NOT_POSSIBLE})
    return entries


def exact_rerun_of_report(store, artifacts: list[dict]) -> dict[str, dict]:
    """The ``exact_rerun`` object of the report's ``restarts`` entry, for every run that
    has a segment on a mixture that is rewritten, reads the fourth word or is
    unresolved. A run that has none is not in the result (its entry holds null).

    A replayable run (``replay_check.replayable`` over those segments, the check
    ``verify`` makes) whose such mixtures are all rewritten gets no step: its restart is
    stated by ``verify`` once the successor shards exist, because the corrected data
    order is built from them. Any other run gets the phase start of the earliest of
    those segments as an assumption, the same segment, step and basis
    ``exact_rerun_restarts`` states for a run that is not replayable. For a mixture that
    reads the fourth word or is unresolved ``verify`` names no corrected mixture, so the
    restart it could state later is not stated."""
    actions = {entry["instance"]: entry["action"] for entry in artifacts
               if entry["kind"] == v.KIND_MIXTURE}
    found: dict[str, dict] = {}
    for run in store.runs():
        stale = []
        for name in store.segments(run):
            held = store.segment(name)
            if held is not None and actions.get(held.mixture_instance_id) in _MAY_CHANGE:
                stale.append(held)
        if not stale:
            continue
        replayable = replay_check.replayable(stale)
        if replayable and all(actions[held.mixture_instance_id] == v.ACTION_REWRITE
                              for held in stale):
            found[run] = {"run_record_replayable": True, "segment": stale[0].name, "step": None,
                          "basis": v.RESTART_EXACT_BY_VERIFY, "step_comparison": None}
        else:
            segment, step = replay_check.phase_start(store, stale[0].name)
            found[run] = {"run_record_replayable": replayable, "segment": segment, "step": step,
                          "basis": _phase_start_basis(actions[stale[0].mixture_instance_id]),
                          "step_comparison": v.STEP_COMPARISON_NOT_POSSIBLE}
    return found


__all__ = ["exact_rerun_of_report", "exact_rerun_restarts"]
