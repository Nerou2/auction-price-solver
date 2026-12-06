"""Fit the current board's clue-equivalent groups without blocking capture."""
from dataclasses import dataclass, replace
from threading import Condition, Thread
from time import monotonic
import logging

import numpy as np

from calculator_groups import BoardInfeasible, grouped_price_draws
from calculator_model import (PriceDistribution, bounds, catalog_weights, current_distribution,
                              packing_footprint, sample_key, tile_indices, with_outlines, weighted_quantiles)
from calculator_trials import board_profiles, partial_trials, receipt_candidates
from calculator_space import ITEMS


class SearchStopped(Exception):
    pass


@dataclass(frozen=True)
class SearchResult:
    distribution: PriceDistribution | None = None
    band: tuple | None = None
    samples: tuple | None = None
    layouts: int = 0
    draws: int = 0
    red_means: tuple = ()
    default_overruled: bool = False
    infeasible: bool = False
    finished: bool = False
    failed: bool = False


class BoardSearch:
    def __init__(self, limits, deadline, observed=None, cases=(), parent=None):
        self.cases, self.parent = cases, parent
        self.observed = observed
        self.limits = limits
        self.deadline = deadline
        self.result = SearchResult()
        self.cancelled = False

    def check(self):
        if self.parent:self.parent.check()
        if self.cancelled or monotonic() >= self.deadline:
            raise SearchStopped

    def current(self):
        if not self.result.finished and monotonic() >= self.deadline:
            self.cancelled = True
            self.result = replace(self.result, finished=True)
        return self.result

    def publish(self, values, mass, source, layouts, reds):
        self.check()
        mass = np.asarray(mass, dtype=float)
        mass /= mass.sum()
        band = tuple(int(round(v/50)*50) for v in weighted_quantiles(values, mass, [.1,.9]))
        dist = current_distribution(values, mass, source)
        means={}
        for n in (0,1,2):
            ix=reds==n
            if ix.any():means[n]=round(float(np.average(values[ix],weights=mass[ix])))
        self.result = SearchResult(dist, band, (values,mass,None), layouts, len(values),
                                   tuple(means.items()), self.result.default_overruled)


class SamplingSlice:
    def __init__(self, job, deadline):
        self.job, self.deadline = job, deadline

    def check(self):
        self.job.check()
        if monotonic() >= self.deadline:raise TimeoutError


def solve_board(state, job):
    # All conditional estimates share the main job's wall-clock deadline.
    main_end = job.deadline - (min(5., max(0.,job.deadline-monotonic())*.35) if job.cases else 0.)
    try:
        sample_board(state,job,main_end)
    except BoardInfeasible:
        if job.observed is None:raise
        job.result=SearchResult(default_overruled=True)
        sample_board(job.observed,job,main_end)
    means=dict(job.result.red_means)
    missing=[(n,case) for n,case in job.cases if n not in means]
    for index,(n,case) in enumerate(missing):
        job.check()
        now=monotonic()
        end=now+(job.deadline-now)/(len(missing)-index)
        branch=BoardSearch(None,end,parent=job)
        try:sample_board(case,branch,end)
        except BoardInfeasible:means[n]=None
        except SearchStopped:pass
        if branch.result.distribution:means[n]=branch.result.distribution.mean
        job.result=replace(job.result,red_means=tuple(means.items()))


def sample_board(state, job, end):
    space = state.space
    facts = with_outlines(state.facts,space)
    if space.covered_count is not None:
        facts = (*facts, ('全部/件数',space.covered_count,space.covered_count))
    area = bounds(state.tiles,facts,state.rows,space.free_caps,metric='area')
    if not area:raise BoardInfeasible
    floors,widths=packing_footprint(state)
    allowed = np.array(receipt_candidates(facts))
    if any(k=='Z/件数' and hi==0 for k,lo,hi in facts):
        allowed &= np.array([i['q']!='Z' for i in ITEMS])
    pools = tuple(tuple(i for i in tile_indices(t) if allowed[i]) for t in state.tiles)
    if any(not pool for pool in pools):raise BoardInfeasible
    hidden = tuple(i for i in range(len(ITEMS)) if allowed[i])
    weights = catalog_weights(sample_key(state))
    # Draw a plausible catalog mix per batch. Its average is the room catalog;
    # only picks satisfying the actual observations enter the final histogram.
    concentration = len(weights)*weights/weights.sum()
    rng = np.random.default_rng(53073)
    def draw_weights():
        return np.maximum(rng.dirichlet(concentration),np.finfo(float).tiny)
    has_price = any(key.split('/')[1] in ('每格均价','单件均价','总价') for key,_,_ in facts)
    values, masses, red_counts, layout_masses = [], [], [], []
    control = SamplingSlice(job, min(end-.2,monotonic()+max(.25,min(3.,(end-monotonic())*.35))))
    for attempt in range(48):
        try:
            control.check()
            profiles = board_profiles(floors,area,8,rng,widths)
            if not len(profiles):raise BoardInfeasible
            trials = partial_trials(space.anchors,pools,hidden,facts,profiles,draw_weights(),(),
                                   conditional=True, board_only=True, domain=(floors,widths), history=space.bottom_history, seed=43081+attempt,
                                   subtotals=(1,2,0)[attempt%3] if has_price else 0,control=control,adjust_red=True)
        except TimeoutError:
            break
        if trials is None:continue
        totals, batches, mass, reds = trials
        valid = np.isfinite(mass) & (mass>0)
        if not valid.any():continue
        red_counts.append(reds[valid])
        values.append(totals[valid])
        masses.append(mass[valid])
        layout_masses.extend(np.bincount(batches[valid], weights=mass[valid]))
        m = np.asarray(layout_masses)
        layouts = int(np.count_nonzero(m))
        job.publish(np.concatenate(values),np.concatenate(masses),'本盘组合推演',layouts,np.concatenate(red_counts))
        # Once sampling succeeds, spend the remaining budget improving it.
        control.deadline = end-.2
        if m.sum()**2 >= 64*(m@m):return
    if job.result.distribution is not None:return

    # Tight receipts can make random proposals too rare. Find legal group
    # configurations, then sample interchangeable values within each one.
    scenarios = {}
    profiles = board_profiles(floors,area,12,rng,widths)
    for profile in profiles:
        job.check()
        remaining = end-monotonic()
        if remaining<.35:break
        try:
            draw = grouped_price_draws(space.anchors,pools,hidden,state.rows,facts,draw_weights(),
                                       int(profile.sum()), min(end-.15,monotonic()+3.8),rng,(floors,widths),space.bottom_history)
        except BoardInfeasible:
            # Failure inside a visually estimated footprint does not disprove
            # the receipts. Keep the preliminary estimate until new evidence.
            if widths[-1]==0 or floors!=space.right_edges:return
            raise
        if draw is None:continue
        signature, totals, mass, reds = draw
        if signature in scenarios:continue
        scenarios[signature] = totals, mass, reds
        outcomes, odds, red_array = map(np.concatenate,zip(*scenarios.values()))
        job.publish(outcomes,odds,'可行摆放粗估',len(scenarios),red_array)


class LiveForecast:
    # Leave time for recognition of the next frame and a display refresh.
    def __init__(self, seconds=14):
        self.seconds = seconds
        self.condition = Condition()
        self.state = self.key = self.job = None
        self.closed = False
        self.thread = Thread(target=self.run, name='board-forecast', daemon=True)
        self.thread.start()

    def request(self, state, limits, started, observed=None, cases=()):
        key = state
        if state is not None and getattr(state, 'turn', 0) >= 2 and state.space:
            # Stage changes and the reference high do not alter a late-round proposal.
            space = state.space
            key = (state.entry, state.tiles, state.facts, state.floors, state.rows,
                   state.reference and state.reference[0], space.anchors, space.right_edges,
                   space.free_caps, space.covered_count, packing_footprint(state),space.bottom_history)
        with self.condition:
            if key is not None:key=(key,observed,tuple(n for n,_ in cases))
            if self.key != key:
                if self.job:
                    self.job.cancelled = True
                self.key = key
                self.state = state
                self.job = BoardSearch(limits, started + self.seconds, observed, cases) if state is not None else None
                self.condition.notify()
            return self.job

    def clear(self):
        self.request(None, None, 0)

    def close(self):
        with self.condition:
            if self.job:
                self.job.cancelled = True
            self.closed = True
            self.condition.notify()

    def run(self):
        previous = None
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self.job is not None and self.job is not previous)
                if self.closed:
                    return
                state, job = self.state, self.job
            previous = job
            failed = False
            try:
                job.check()
                solve_board(state,job)
            except SearchStopped:
                pass
            except BoardInfeasible:
                job.result = SearchResult(infeasible=True)
            except Exception:
                logging.exception('Current-board forecast failed')
                failed = True
            finally:
                job.result = replace(job.result, finished=True, failed=failed)
