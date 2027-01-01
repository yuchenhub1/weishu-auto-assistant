"""Saved bench positions are one-based. All runtime slots are zero-based."""
from math import isfinite


def numbers(cfg):
    """Validate the saved list. Never silently drop invalid protection settings."""
    opt = cfg if isinstance(cfg, dict) else getattr(cfg, 'strategy', {})
    if not isinstance(opt, dict):
        raise ValueError('策略设置格式无效，无法核对备战区保护格。')
    saved = opt.get('protected_slots', [])
    if not isinstance(saved, list) or any(type(n) is not int or not 1 <= n <= 10 for n in saved):
        raise ValueError('备战区保护格需要 1 到 10 的整数列表。')
    return sorted(set(saved))


def indices(cfg):
    return frozenset(n - 1 for n in numbers(cfg))


def is_protected(cfg, slot, session=None):
    """Re-read the configured slots and include protections kept for this run."""
    protected = getattr(session, 'protected', None)
    return slot in indices(cfg) or isinstance(protected, (set, frozenset)) and slot in protected


def require_unprotected(cfg, slot, action='出售', session=None):
    """Fail closed immediately before an action, even if the earlier plan was valid."""
    if type(slot) is not int or not 0 <= slot < 10:
        raise RuntimeError(f'无法确定唯一的备战区格位，已取消{action}。')
    if is_protected(cfg, slot, session):
        raise RuntimeError(f'备战区第 {slot+1} 格受保护，已取消{action}。')


def slot_at(layout, x, y):
    """Convert an absolute, unzoomed position using the calibrated sale geometry."""
    if not layout or x is None or y is None:
        raise RuntimeError('无法确认目标格位，已取消操作。')
    center = layout.sale_center(x, y)
    matches = [i for i in range(10) if layout.target(i) == center]
    if len(matches) != 1:
        raise RuntimeError('未能确认唯一的备战区格位，已取消操作。')
    return matches[0]


def require_drop(cfg, layout, slot, drop_x, session=None):
    """Verify the adjusted absolute drop position after the in-game bench zoom."""
    require_unprotected(cfg, slot, '投币', session)
    zoom = cfg.coin_zoom_scale
    if (not layout or not isfinite(zoom) or not .8 <= zoom <= 1.5
            or drop_x is None or not isfinite(drop_x)):
        raise RuntimeError('放大后的投币位置无法核对，已停止。')
    center = layout.origin[0] + layout.size[0] / 2
    unzoomed = center + (drop_x - center) / zoom
    target_x, target_y = layout.target(slot)
    actual = slot_at(layout, unzoomed, target_y)
    require_unprotected(cfg, actual, '投币', session)
    # A custom box may cover more than half the distance to its neighbour.
    # Ambiguous edge positions must never be rounded into an allowed slot.
    if actual != slot or any(abs(unzoomed - layout.target(i)[0]) <= abs(unzoomed - target_x)
                             for i in range(10) if i != slot):
        raise RuntimeError('放大后投币落点偏离原定格位，已取消投币。')
