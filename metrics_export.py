"""Local run summaries. Each export reads one snapshot and never consumes alerts."""
from __future__ import annotations

import csv
from datetime import datetime
from io import StringIO
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from tkinter import TclError, filedialog

from adaptive_speed import MODES
from runtime_metrics import STAGES, WINDOW


_HEADER = ('类别', '对象', '指标', '数值', '单位', '测量次数', '统计口径')
_STAGE_NOTES = {
    '截图': '主循环取得商店画面的耗时。',
    '识别': '主循环筛选和匹配商店候选的耗时。',
    '刷新': '相邻连续刷新点击的间隔。每段首击没有间隔样本。',
    '拖币': '从开始拖动到松手，不含后续到账核验。',
    '出售': '从选中待售目标到确认售出，仅计已确认的操作。',
}
_ACTIVE = '只统计有效运行时间，含交易，扣除等待前台的时间。'
_BALANCE = '只计算已确认余额的正向差额，不根据出售次数或投币次数推算。'
_ECON = '经济组按每段独立计算后相加，跨组变化不计入。'
_HEALTH = '交易或等待前台时暂停计时。'


def _rows(engine, captured_at=None):
    metrics = getattr(engine, 'metrics', None)
    if metrics is None:
        raise ValueError('暂无运行汇总。请在本次运行期间或停止后导出。')
    data = metrics.snapshot()
    if not isinstance(data, dict) or not data.get('health'):
        raise ValueError('暂时无法读取运行指标，请稍后重试。')
    rows = []

    def add(group, item, key, value, unit='', measurements=None, note=''):
        if isinstance(value, float):
            value = round(value, 3) if math.isfinite(value) else None
        if isinstance(value, bool):
            value = None
        rows.append((group, item, key, value, unit, measurements, note))

    health = data['health']
    speed = getattr(engine, 'speed', None)
    if captured_at:
        add('运行', '汇总', '导出时间', captured_at, note='本机时间。已停止的运行保留停止时的统计。')
    add('运行', '汇总', '状态', health.get('state'))
    if speed is not None:
        add('运行', '速度', '设置', MODES.get(getattr(speed, 'mode', None)))
        add('运行', '速度', '实际档位', getattr(speed, 'label', None))
    elapsed = data.get('elapsed')
    add('运行', '时长', '全程有效时间', elapsed, '秒', note=_ACTIVE)
    add('运行', '时长', '经济组有效时间', data.get('economy_elapsed'), '秒')
    for item, key in [('刷新', 'refresh_per_min'), ('合成', 'merge_per_min')]:
        add('效率', item, '累计次数', data.get('stats', {}).get(item), '次')
        add('效率', item, '每分钟次数', data.get(key) if elapsed else None, '次/分钟',
            note='累计次数除以有效运行分钟数。')

    for item, prefix in [('全程', ''), ('经济组', 'economy_')]:
        n = data.get(prefix + 'funds_count')
        add('资金', item, '确认读数', n, '次')
        if not prefix:
            add('资金', item, '首次确认余额', data.get('funds_start'))
            add('资金', item, '最近确认余额', data.get('funds_current'))
        # A single balance establishes a baseline, never a measured gain.
        usable = n is not None and n >= 2
        add('资金', item, '累计增加', data.get(prefix + 'income') if usable else None,
            measurements=n, note=_BALANCE if not prefix else _ECON)
        add('资金', item, '净变化', data.get(prefix + 'net') if usable else None,
            measurements=n, note='末次确认余额减去首次确认余额，包含支出。' if not prefix else _ECON)
    pacts = data.get('pacts', {})
    if not pacts:
        add('盟约', '层数', '增长', None, note='暂无已确认的盟约读数。')
    for name, values in pacts.items():
        for label, key in [('起始', 'start'), ('当前', 'current'), ('增加', 'gain')]:
            add('盟约', name, label, values.get(key), '层')
        add('盟约', name, '每分钟增加', values.get('per_min') if elapsed else None, '层/分钟',
            note='确认新增层数除以有效运行分钟数。')
    for stage in STAGES:
        stats = data.get('timings', {}).get(stage, {})
        n = stats.get('count', 0)
        recent = min(n, WINDOW)
        add('性能', stage, '测量次数', n, '次', note=_STAGE_NOTES[stage])
        for label, key, count in (('最新', 'last_ms', min(n, 1)), ('全程平均', 'mean_ms', n),
                                  ('中位数', 'p50_ms', recent), ('P95', 'p95_ms', recent)):
            note = f'最近 {WINDOW} 次以内的样本。' if key.startswith('p') else ''
            add('性能', stage, label, stats.get(key) if count else None, '毫秒', count, note)

    add('健康', '内存', '进程工作集', health.get('memory_mb'), 'MiB')
    add('健康', '内存', '较预热后变化', health.get('growth_mb'), 'MiB',
        note='有效运行满 15 秒后的首次有效内存采样为基线。')
    add('健康', '检查', '连续异常', health.get('errors'), '次')
    add('健康', '检查', '未刷新或成交', health.get('stalled_s'), '秒', note=_HEALTH)
    add('健康', '检查', '未确认收益或进展', health.get('idle_s'), '秒', note=_HEALTH)
    add('健康', '检查', '当前提示', '\n'.join(health.get('alerts') or ('暂无告警',)))
    return rows


def _csv_cell(value):
    # Arbitrary pact names and diagnostic messages must remain text in Excel.
    if isinstance(value, str) and value.lstrip(' \t\r\n\ufeff').startswith(('=', '+', '-', '@')):
        return "'" + value
    return value


def _as_csv(rows):
    output = StringIO(newline='')
    writer = csv.writer(output)
    writer.writerow(_HEADER)
    for row in rows:
        writer.writerow([_csv_cell(value) for value in row])
    return output.getvalue()


def _as_text(rows):
    lines = ['运行汇总', '未确认或尚无样本的数值以「—」表示。']
    groups = {}
    for group, item, key, value, unit, _, note in rows:
        fields, notes = groups.setdefault(group, ({}, {}))
        shown = '—' if value is None else ' '.join(str(value).splitlines()) + unit
        fields.setdefault(item, []).append(f'{key} {shown}')
        if note and group != '性能':
            notes[note] = None
    for group, (fields, notes) in groups.items():
        lines.extend(('', f'【{group}】'))
        for item, parts in fields.items():
            lines.append(' '.join(item.splitlines()) + '    ' + '    '.join(parts))
            if group == '性能':
                lines.append('    ' + _STAGE_NOTES[item])
        if group == '性能':
            lines.append(f'中位数和 P95 仅用最近 {WINDOW} 次，样本不足时使用已有记录。')
        else:
            lines.extend(notes)
    return '\n'.join(lines) + '\n'


def csv_text(engine):
    """Return a CSV string for a running engine or the most recently stopped one."""
    return _as_csv(_rows(engine))


def text_report(engine):
    """Return the same summary as plain text, without changing any run state."""
    return _as_text(_rows(engine))


def _write(path, rows):
    suffix = path.suffix.lower()
    if suffix not in ('.csv', '.txt'):
        raise ValueError('请将运行汇总保存为 .csv 或 .txt 文件。')
    content = _as_csv(rows) if suffix == '.csv' else _as_text(rows)
    tmp = None
    try:
        with NamedTemporaryFile('w', dir=path.parent, suffix='.tmp', delete=False,
                                encoding='utf-8-sig', newline='') as output:
            tmp = Path(output.name)
            output.write(content)
        tmp.replace(path)
        tmp = None
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def save_dialog(app):
    """Freeze the selected run before the native save dialog starts its event loop."""
    engine = getattr(app, 'engine', None)
    if engine is None:
        engine = getattr(app, 'last_engine215', None)
    if engine is None:
        app.ui.notice('暂无运行汇总。请在本次运行期间或停止后导出。')
        return None
    try:
        now = datetime.now().astimezone()
        rows = _rows(engine, now.isoformat(' ', timespec='seconds'))
        name = filedialog.asksaveasfilename(
            parent=app.root, title='导出运行汇总', initialdir=str(app.base_dir),
            initialfile=now.strftime('运行汇总_%Y%m%d_%H%M%S'), defaultextension='.csv',
            filetypes=[('CSV 表格', '*.csv'), ('文本报告', '*.txt')])
        if not name:
            return None
        path = Path(name)
        _write(path, rows)
    except (OSError, ValueError, TypeError, AttributeError, KeyError, RuntimeError, TclError) as exc:
        app.ui.error('导出运行汇总失败', str(exc))
        return None
    app.ui.notice(f'运行汇总已保存到 {path}')
    return path
