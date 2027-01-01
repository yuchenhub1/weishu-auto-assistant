"""Rank eligible shop templates without changing their detector or click coordinates.

All indices are local to the *enabled* template list. Only confirmed, ordinary
copies belong in counts. Unknown units and elites never qualify as a pair.
"""
from collections import defaultdict


class Planner:
    def __init__(self, operator_indices):
        self.operators = frozenset(operator_indices)
        self.pending = None

    def choose(self, shot, templates, indices, counts, full, threshold, priority=None,
               prepared=None, replacements=None):
        """Apply the same ranking to the active group and its affordable subset.

        Each tier uses the original best_match and threshold. Only a passing
        match can win a tier. Keep original score tie-breaking within a tier.
        """
        import core
        if self.pending is not None:
            if full:
                raise RuntimeError("满员时购买第三张后未确认合成，停止重复购买和刷新。")
            self.confirmed()

        groups = defaultdict(list)
        priority = priority or {}
        for index in indices:
            if index in self.operators:
                held = counts.get(index, 0)
                pair = held == 2
                if full and not pair:
                    continue
                key = (pair, priority.get(index, 0), held == 1)
            else:
                # Equipment uses neither a bench slot nor an operator priority.
                key = (False, 0, False)
            groups[key].append(index)

        fallback = core.MatchResult()
        # Share preprocessing across tiers of this one screenshot only.
        if prepared is None:
            prepared = {}
        for key in sorted(groups, reverse=True):
            local = groups[key]
            # A cheaper copy competes at its own score in the original tier.
            # Do not search the rejected copy again or change the order of ties.
            pending = [i for i in local if i not in replacements] if replacements else local
            if pending:
                match = core.best_match(shot, [templates[i] for i in pending], prepared)
                if match.template_index >= 0:
                    match.template_index = pending[match.template_index]
            else:
                match = core.MatchResult()
            if replacements and len(pending) != len(local):
                contenders = (replacements[i] if i in replacements else match
                              for i in local if i in replacements or i == match.template_index)
                match = max(contenders, key=lambda hit: hit.score)
            if match.template_index < 0:
                continue
            if match.score >= threshold:
                return match
            if match.score > fallback.score:
                fallback = match
        return fallback

    def clicked(self, result, full, shot=None):
        """Never buy a second card on a full bench before the first merge settles."""
        if full and result.template_index in self.operators:
            self.pending = result.template_index

    def confirmed(self):
        self.pending = None

    def check_refresh(self, allowed, counts, full):
        """Call only when there is no purchase, just before spending a refresh."""
        if not full:
            self.confirmed()
            return
        if self.pending is not None:
            raise RuntimeError("备战区仍满，上一笔合成没有确认，停止刷新。")
        candidates = self.operators.intersection(allowed)
        if self.operators and not any(counts.get(i) == 2 for i in candidates):
            raise RuntimeError("备战区已满，当前可买的干员中没有可确认的同名两张，停止刷新。请先腾出空位。")
