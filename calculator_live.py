"""Run the current board's item search without holding up capture or the HUD."""
from dataclasses import dataclass, replace
from threading import Condition, Thread
from time import monotonic
import logging

from calculator_model import PriceDistribution, simulate_board, summarize_trials


class SearchStopped(Exception):
    pass


@dataclass(frozen=True)
class SearchResult:
    band: tuple | None = None
    distribution: PriceDistribution | None = None
    samples: tuple | None = None
    effective: float = 0.
    finished: bool = False
    failed: bool = False


class BoardSearch:
    def __init__(self, limits, deadline):
        self.limits = limits
        self.deadline = deadline
        self.result = SearchResult()
        self.cancelled = False

    def check(self):
        if self.cancelled or monotonic() >= self.deadline:
            raise SearchStopped

    def current(self):
        if not self.result.finished and monotonic() >= self.deadline:
            self.cancelled = True
            self.result = replace(self.result, finished=True)
        return self.result

    def publish(self, trials):
        self.check()
        band, distribution, effective = summarize_trials(trials, self.limits)
        self.check()
        if (bool(distribution), effective) >= (bool(self.result.distribution), self.result.effective):
            self.result = SearchResult(band, distribution, trials, effective)


class LiveForecast:
    # Leave time for recognition of the next frame and a display refresh.
    def __init__(self, seconds=14):
        self.seconds = seconds
        self.condition = Condition()
        self.state = self.key = self.job = None
        self.closed = False
        self.thread = Thread(target=self.run, name='board-forecast', daemon=True)
        self.thread.start()

    def request(self, state, limits, started):
        key = state
        if state is not None and getattr(state, 'turn', 0) >= 2 and state.space:
            # Stage changes and the reference high do not alter a late-round proposal.
            space = state.space
            key = (state.entry, state.tiles, state.facts, state.floors, state.rows,
                   state.reference and state.reference[0], space.anchors, space.right_edges,
                   space.free_caps, space.covered_count)
        with self.condition:
            if self.key != key:
                if self.job:
                    self.job.cancelled = True
                self.key = key
                self.state = state
                self.job = BoardSearch(limits, started + self.seconds) if state is not None else None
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
                trials = simulate_board(state, True, job)
                if trials is not None:
                    job.publish(trials)
            except SearchStopped:
                pass
            except Exception:
                logging.exception('Current-board forecast failed')
                failed = True
            finally:
                job.result = replace(job.result, finished=True, failed=failed)
