"""Limit a purchase to its selected cell within the six-card shop."""
import cv2

import shop_names


def _slot(shot, hit):
    # Use the same division as shop_prices, including at fractional boundaries.
    return int(hit.center[0] * 6 // shot.shape[1])


def _text(words, key, slot, index):
    import core
    score, x, y, w, h = shop_names.search(words, key, slot)
    return core.MatchResult(score, x, y, index, w, h)


def _literal(shot, template, slots, index):
    """Split one heatmap by card centre, not by the template's left edge."""
    import core
    if not getattr(template, 'has_signal', True):
        return
    h, w = template.height, template.width
    if h > shot.shape[0] or w > shot.shape[1]:
        return
    width = shot.shape[1]
    # Limit a verification retry to the requested centre range. Keep the
    # overlapping margins needed when a wide custom crop straddles a seam.
    edges = [min(width-w+1, max(0, (width*j + 5)//6 - w//2)) for j in range(7)]
    offset, stop = edges[slots[0]], edges[slots[-1]+1]
    if stop <= offset:
        return
    scores = cv2.matchTemplate(shot[:, offset:stop+w-1], template.rgb, cv2.TM_CCOEFF_NORMED)
    for slot in slots:
        left, right = edges[slot] - offset, edges[slot+1] - offset
        if right <= left:
            continue
        _, score, _, (x, y) = cv2.minMaxLoc(scores[:, left:right])
        if score > 0:
            yield core.MatchResult(score, offset+left+x, y, index, w, h)


def alternatives(shot, template, original, prepared, threshold):
    """Run only after a failed price check. Reuse the same frame's text peaks."""
    if shot is None or not shot.size or not getattr(template, 'has_signal', True):
        return []
    index = original.template_index
    rejected = _slot(shot, original)
    slots = [i for i in range(6) if i != rejected]
    if template.shop_text:
        words = prepared.get('words') if prepared.get('image') is shot else None
        if words is None:
            words = shop_names.prepare(shot, single=True)
        hits = (_text(words, template.shop_text, j, index) for j in slots)
    else:
        hits = _literal(shot, template, slots, index)
    return sorted((hit for hit in hits if hit.score > 0 and hit.score >= threshold
                   and _slot(shot, hit) != rejected), key=lambda hit: -hit.score)


def verify(shot, template, original):
    """Recheck only the original card. Never reuse pixels from the first pass."""
    import core
    if shot is None or not shot.size:
        return core.MatchResult()
    slot = _slot(shot, original)
    if not 0 <= slot < 6:
        return core.MatchResult()
    index = original.template_index
    if getattr(template, 'shop_text', ''):
        if not getattr(template, 'has_signal', True):
            return core.MatchResult()
        words = shop_names.prepare(shot, single=True)
        hit = _text(words, template.shop_text, slot, index)
    else:
        hit = core.match_purchase(shot, template)
        if hit.score > 0 and _slot(shot, hit) != slot and template is not None:
            hit = next(_literal(shot, template, [slot], index), core.MatchResult())
    if hit.score <= 0 or _slot(shot, hit) != slot:
        return core.MatchResult()
    hit.template_index = index
    return hit
