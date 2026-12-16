#!/usr/bin/env python3
"""
CRT 2pm deep-sweep PAPER TRACKER
--------------------------------
Runs once a day (GitHub Actions). For each pair it downloads the latest candles from OANDA,
replays the exact backtested rules, tracks virtual trades until stop or target, keeps a trade
log in ./state, and sends a Telegram report. Nothing is ever traded.

Rules (same as the 2021-2025 backtest):
  1. Candle 1 = 05:00-09:00 New York (10am-2pm UK). Candle 2 = 09:00-13:00 NY (2pm-6pm UK).
  2. Candle 2 sweeps ONE side of candle 1 and closes back inside it.
  3. Sweep depth >= 0.37 x ATR(14) of the New-York-aligned 4H candles.
  4. After candle 2 closes, a 15m close beyond the latest 15m swing point (before 17:00 NY).
  5. Limit entry at the latest 15m fair value gap of that move; fill window ends 8h after candle 2 closes;
     cancelled if price reaches the target area first.
  6. Stop = sweep wick +/- 2 pips. Target = 2R. Held until stop or target. Costs deducted per trade.
"""
import os, sys, json, argparse
from pathlib import Path
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parent
STATE_DIR = ROOT / 'state'
NY, UK, UTC = 'America/New_York', 'Europe/London', 'UTC'


# ------------------------------------------------------------------ config / helpers
def load_config(path=None):
    with open(path or ROOT / 'config.yml', encoding='utf-8') as f:
        return yaml.safe_load(f)


def pip_size(pair):
    return 0.01 if pair.endswith('JPY') else 0.0001


def oanda_symbol(pair):
    return pair[:3] + '_' + pair[3:]


def to_ny_naive(df):
    if df.empty:
        return df
    out = df.copy()
    out.index = out.index.tz_convert(NY).tz_localize(None)
    return out[~out.index.duplicated()].sort_index()


def ny_to_utc(ts):
    return pd.Timestamp(ts).tz_localize(NY, ambiguous=False, nonexistent='shift_forward').tz_convert(UTC)


def ny_to_uk_str(ts, fmt='%a %d %b %H:%M'):
    try:
        return ny_to_utc(ts).tz_convert(UK).strftime(fmt)
    except Exception:
        return str(ts)


def fmt_px(pair, p):
    return f'{p:.3f}' if pair.endswith('JPY') else f'{p:.5f}'


def wilder_atr(b, n=14):
    tr = pd.concat([b.high - b.low, (b.high - b.close.shift()).abs(), (b.low - b.close.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def atr_at(atr, ts):
    s = atr[atr.index <= ts]
    return float(s.iloc[-1]) if len(s) else float('nan')


# ------------------------------------------------------------------ data source
class Oanda:
    def __init__(self, token, live=False):
        self.base = 'https://api-fxtrade.oanda.com' if live else 'https://api-fxpractice.oanda.com'
        self.s = requests.Session()
        self.s.headers['Authorization'] = f'Bearer {token}'

    def _get(self, instrument, params):
        r = self.s.get(f'{self.base}/v3/instruments/{instrument}/candles', params=params, timeout=30)
        if r.status_code != 200:
            raise RuntimeError(f'OANDA {instrument} HTTP {r.status_code}: {r.text[:300]}')
        rows = []
        for c in r.json().get('candles', []):
            if not c.get('complete'):
                continue
            p = c['bid']
            rows.append((c['time'], float(p['o']), float(p['h']), float(p['l']), float(p['c'])))
        df = pd.DataFrame(rows, columns=['t', 'open', 'high', 'low', 'close'])
        df['t'] = pd.to_datetime(df.t, utc=True)
        return df.set_index('t')

    @staticmethod
    def _iso(ts):
        return pd.Timestamp(ts).tz_convert(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')

    def candles(self, instrument, granularity, start_utc, end_utc, chunk):
        parts, cur = [], start_utc
        while cur < end_utc:
            nxt = min(cur + chunk, end_utc)
            parts.append(self._get(instrument, {
                'granularity': granularity, 'price': 'B', 'from': self._iso(cur), 'to': self._iso(nxt),
                'alignmentTimezone': NY, 'dailyAlignment': 17}))
            cur = nxt
        parts = [p for p in parts if not p.empty]
        if not parts:
            return pd.DataFrame(columns=['open', 'high', 'low', 'close'])
        df = pd.concat(parts)
        return df[~df.index.duplicated()].sort_index()

    def load(self, pair, start_utc, end_utc):
        inst = oanda_symbol(pair)
        m1 = self.candles(inst, 'M1', start_utc, end_utc, pd.Timedelta(days=3))
        h4 = self.candles(inst, 'H4', start_utc - pd.Timedelta(days=90), end_utc, pd.Timedelta(days=200))
        return to_ny_naive(m1), to_ny_naive(h4)


# ------------------------------------------------------------------ the rules
def session_times(day, P):
    d0 = pd.Timestamp(day)
    c2s = d0 + pd.Timedelta(hours=P['sweep_candle_hour_ny'])
    c1s = c2s - pd.Timedelta(hours=4)
    c2e = c2s + pd.Timedelta(hours=4)
    c3e = c2e + pd.Timedelta(hours=4)
    exp = c2e + pd.Timedelta(hours=P['order_expiry_hours'])
    return c1s, c2s, c2e, c3e, exp


def evaluate_session(pair, m1, atr, day, P):
    """Return dict(status=no_data|no_setup|not_filled|cancelled|filled, ...)."""
    c1s, c2s, c2e, c3e, exp = session_times(day, P)
    pip = pip_size(pair)
    cost = P['cost_pips'][pair] * pip
    r1 = m1[(m1.index >= c1s) & (m1.index < c2s)]
    r2 = m1[(m1.index >= c2s) & (m1.index < c2e)]
    if len(r1) < 120 or len(r2) < 120:
        return dict(status='no_data', reason='market closed or data missing')
    c1h, c1l = r1.high.max(), r1.low.min()
    c2h, c2l, c2c = r2.high.max(), r2.low.min(), r2.close.iloc[-1]
    up, dn = c2h > c1h, c2l < c1l
    if up == dn:
        return dict(status='no_setup', reason='swept both sides' if up else 'no sweep of the 10am candle')
    if not (c1l < c2c < c1h):
        return dict(status='no_setup', reason='2pm candle closed outside the 10am range')
    s = -1 if up else 1
    a = atr_at(atr, c1s)
    depth = (c1l - c2l) if s == 1 else (c2h - c1h)
    if not np.isfinite(a) or a <= 0:
        return dict(status='no_data', reason='ATR unavailable')
    side = 'BUY' if s == 1 else 'SELL'
    if depth < P['deep_sweep_atr'] * a:
        return dict(status='no_setup', side=side, reason=f'{side.lower()} sweep too shallow ({depth / a:.2f}x ATR, need {P["deep_sweep_atr"]})')
    buf = P['stop_buffer_pips'] * pip
    stop = c2l - buf if s == 1 else c2h + buf
    te = r2.low.idxmin() if s == 1 else r2.high.idxmax()   # first time the extreme printed
    w = m1[(m1.index >= te.floor('15min')) & (m1.index < c3e)]
    m15 = w.resample('15min', label='left', closed='left').agg(
        {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'}).dropna()
    MT, MH, ML, MC = m15.index, m15.high.values, m15.low.values, m15.close.values
    piv, bos = None, None
    for m in range(1, len(m15)):
        p = m - 1
        if p - 1 >= 0:
            if s == 1 and MH[p] > MH[p - 1] and MH[p] > MH[m]:
                piv = MH[p]
            if s == -1 and ML[p] < ML[p - 1] and ML[p] < ML[m]:
                piv = ML[p]
        if MT[m] >= c2e and piv is not None and ((s == 1 and MC[m] > piv) or (s == -1 and MC[m] < piv)):
            bos = m
            break
    if bos is None:
        return dict(status='no_setup', side=side, reason=f'{side.lower()} sweep, but no 15m break of structure')
    lvl = None
    for m in range(bos, 1, -1):
        if s == 1 and ML[m] > MH[m - 2]:
            lvl = ML[m]; break
        if s == -1 and MH[m] < ML[m - 2]:
            lvl = MH[m]; break
    if lvl is None:
        return dict(status='no_setup', side=side, reason=f'{side.lower()} break of structure, but no 15m FVG')
    rr = P['reward_risk']
    tchk = lvl + s * rr * abs(lvl - stop)
    win = m1[(m1.index >= MT[bos] + pd.Timedelta(minutes=15)) & (m1.index < exp)]
    fill = np.nonzero((win.low.values <= lvl) if s == 1 else (win.high.values >= lvl))[0]
    hit = np.nonzero((win.high.values >= tchk) if s == 1 else (win.low.values <= tchk))[0]
    base = dict(side=side, limit=float(lvl), stop=float(stop), setup_time=str(MT[bos] + pd.Timedelta(minutes=15)))
    if not len(fill):
        return dict(status='not_filled', reason='limit order not filled in time', **base)
    if len(hit) and hit[0] < fill[0]:
        return dict(status='cancelled', reason='price hit the target area before filling', **base)
    k = fill[0]
    op = win.open.values[k]
    px = min(lvl, op) if s == 1 else max(lvl, op)
    risk = (px - stop) * s
    if risk <= cost or risk < P.get('min_stop_pips', 0) * pip:
        return dict(status='no_setup', side=side, reason='stop too small after costs')
    tgt = px + s * rr * risk
    trade = dict(pair=pair, session=str(day), side=side, dir=s, entry_time=str(win.index[k]), entry=float(px),
                 stop=float(stop), target=float(tgt), risk=float(risk), cost=float(cost), status='open',
                 checked_to=str(win.index[k] - pd.Timedelta(minutes=1)), exit_time='', exit=None, R=None, result='')
    return dict(status='filled', trade=trade, **base)


def advance_trade(tr, m1, until=None):
    """Walk a virtual trade forward through M1 bars after tr['checked_to'] (and before `until`)."""
    if tr['status'] != 'open':
        return tr
    start = pd.Timestamp(tr['checked_to'])
    w = m1[m1.index > start]
    if until is not None:
        w = w[w.index < until]
    if w.empty:
        return tr
    s = tr['dir']
    st = np.nonzero((w.low.values <= tr['stop']) if s == 1 else (w.high.values >= tr['stop']))[0]
    tg = np.nonzero((w.high.values >= tr['target']) if s == 1 else (w.low.values <= tr['target']))[0]
    fs = st[0] if len(st) else None
    ft = tg[0] if len(tg) else None
    if fs is None and ft is None:
        tr['checked_to'] = str(w.index[-1])
        return tr
    if ft is None or (fs is not None and fs <= ft):        # same bar -> stop (conservative)
        j, px, res = fs, tr['stop'], 'stop'
    else:
        j, px, res = ft, tr['target'], 'target'
    tr.update(status='closed', result=res, exit=float(px), exit_time=str(w.index[j]), checked_to=str(w.index[j]),
              R=round(((px - tr['entry']) * s - tr['cost']) / tr['risk'], 3))
    return tr


# ------------------------------------------------------------------ state
def load_state(cfg):
    f = STATE_DIR / 'state.json'
    if f.exists():
        return json.loads(f.read_text())
    return dict(last_processed=None, trades=[], started=None, history=[])


def save_state(st):
    STATE_DIR.mkdir(exist_ok=True)
    (STATE_DIR / 'state.json').write_text(json.dumps(st, indent=1, default=str))
    cols = ['session', 'pair', 'side', 'entry_time', 'entry', 'stop', 'target', 'status', 'result', 'exit_time', 'exit', 'R']
    df = pd.DataFrame(st['trades'])
    if not df.empty:
        df = df[cols].copy()
        for c in ['entry_time', 'exit_time']:
            df[c] = [ny_to_uk_str(x, '%Y-%m-%d %H:%M') if isinstance(x, str) and x else '' for x in df[c]]
        for c in ['entry', 'stop', 'target', 'exit']:
            df[c] = [round(v, 3 if p.endswith('JPY') else 5) if v is not None and v == v else v for v, p in zip(df[c], df['pair'])]
        df.rename(columns={'entry_time': 'entry_time_uk', 'exit_time': 'exit_time_uk'}, inplace=True)
        df.to_csv(STATE_DIR / 'trades.csv', index=False)
    h = pd.DataFrame(st['history'])
    if not h.empty:
        h.to_csv(STATE_DIR / 'daily_log.csv', index=False)


# ------------------------------------------------------------------ processing
def sessions_to_process(st, cfg, now_utc):
    P = cfg['strategy']
    if st['last_processed']:
        d = date.fromisoformat(st['last_processed']) + timedelta(days=1)
    elif cfg.get('start_date'):
        d = date.fromisoformat(str(cfg['start_date']))
    else:
        d = (now_utc.tz_convert(NY) - pd.Timedelta(days=1)).date()
    out = []
    while True:
        _, _, _, _, exp = session_times(d, P)
        if ny_to_utc(exp) + pd.Timedelta(minutes=5) > now_utc:
            break
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
        if len(out) > 400:
            break
    return out


def process(st, cfg, data, days, now_ny):
    """data[pair] = (m1, h4) as NY-naive frames. Mutates st, returns list of events."""
    P = cfg['strategy']
    events = []
    for pair in cfg['pairs']:
        m1, h4 = data[pair]
        atr = wilder_atr(h4) if not h4.empty else pd.Series(dtype=float)
        for day in days:
            _, _, c2e, _, exp = session_times(day, P)
            open_tr = [t for t in st['trades'] if t['pair'] == pair and t['status'] == 'open']
            for t in open_tr:
                before = t['status']
                advance_trade(t, m1, until=c2e)
                if before == 'open' and t['status'] == 'closed':
                    events.append(dict(kind='closed', day=str(day), trade=t))
            if any(t['pair'] == pair and t['status'] == 'open' for t in st['trades']):
                ev = dict(status='skipped', reason='previous trade still open')
            else:
                ev = evaluate_session(pair, m1, atr, day, P)
                if ev['status'] == 'filled':
                    st['trades'].append(ev['trade'])
            st['history'].append(dict(session=str(day), pair=pair, status=ev['status'], side=ev.get('side', ''),
                                      reason=ev.get('reason', '')))
            events.append(dict(kind='session', day=str(day), pair=pair, ev=ev))
        for t in st['trades']:
            if t['pair'] == pair and t['status'] == 'open':
                advance_trade(t, m1, until=None)
                if t['status'] == 'closed':
                    events.append(dict(kind='closed', day=str(days[-1]) if days else '', trade=t))
    if days:
        st['last_processed'] = str(days[-1])
    return events


# ------------------------------------------------------------------ messages
def build_messages(st, cfg, events, days, first_run):
    M = cfg['messages']
    E = M.get('emoji', True)
    ic = (lambda e, plain: e if E else plain)
    money = float(M.get('money_per_R') or 0)
    cur = M.get('currency_symbol', '£')

    def rtxt(R):
        t = f'{R:+.2f}R'
        if money:
            t += f' (≈ {"+" if R >= 0 else "-"}{cur}{abs(R) * money:,.2f})'
        return t

    def trade_line(t, pfx):
        line = f'{pfx} {t["pair"]} {t["side"]}'
        if M.get('show_prices', True):
            line += f' @ {fmt_px(t["pair"], t["entry"])} · SL {fmt_px(t["pair"], t["stop"])} · TP {fmt_px(t["pair"], t["target"])}'
        if M.get('show_times', True):
            line += f' · filled {ny_to_uk_str(t["entry_time"], "%a %d %b %H:%M")} UK'
        return line

    msgs = []
    if first_run:
        msgs.append(f'{ic("✅", "")} CRT paper tracker connected.\nTracking {", ".join(cfg["pairs"])}. '
                    f'Reports arrive once a day after the order window closes (~2-4am UK). Nothing is traded.')

    closed_by_day = {}
    for e in events:
        if e['kind'] == 'closed':
            closed_by_day.setdefault(e.get('day') or (str(days[-1]) if days else ''), []).append(e['trade'])
    closed = [t for v in closed_by_day.values() for t in v]
    by_day = {}
    for e in events:
        if e['kind'] == 'session':
            by_day.setdefault(e['day'], []).append(e)

    def summary(title, cl):
        if not cl:
            return f'{title}\nNo closed trades.'
        R = np.array([t['R'] for t in cl])
        wins = int((R > 0).sum())
        lines = [title, f'{len(cl)} trade{"s" if len(cl) != 1 else ""} · {wins}W/{len(cl) - wins}L ({wins / len(cl) * 100:.0f}% win rate) · {rtxt(float(R.sum()))}']
        if M.get('summary_by_pair', True):
            for p in cfg['pairs']:
                rp = [t['R'] for t in cl if t['pair'] == p]
                if rp:
                    lines.append(f'  {p}: {len(rp)} trade{"s" if len(rp) != 1 else ""}, {rtxt(float(sum(rp)))}')
        return '\n'.join(lines)

    pending_summaries = []
    for day in [str(d) for d in days]:
        evs = by_day.get(day, [])
        new = [e for e in evs if e['ev']['status'] == 'filled']
        other = [e for e in evs if e['ev']['status'] in ('not_filled', 'cancelled')]
        quiet = [e for e in evs if e['ev']['status'] in ('no_setup', 'no_data', 'skipped')]
        day_closed = closed_by_day.get(day, [])
        nothing = not new and not other and not day_closed
        if nothing and M.get('skip_quiet_days', False):
            continue
        lines = [f'{ic("📊", "")} CRT tracker · session {pd.Timestamp(day).strftime("%a %d %b %Y")}'.strip()]
        if new:
            lines.append('')
            lines.append('New trades')
            for e in new:
                lines.append(trade_line(e['ev']['trade'], ic('🟢', '+')))
        if other and M.get('show_missed_orders', True):
            lines.append('')
            lines.append('Setups that did not trade')
            for e in other:
                ev = e['ev']
                lines.append(f'{ic("⚪", "-")} {e["pair"]} {ev["side"]}: {ev["reason"]}')
        if day_closed:
            lines.append('')
            lines.append('Closed')
            for t in day_closed:
                mark = ic('🎯', '[TP]') if t['result'] == 'target' else ic('🛑', '[SL]')
                lines.append(f'{mark} {t["pair"]} {t["side"]} {rtxt(t["R"])} · {"target" if t["result"] == "target" else "stop"} hit '
                             f'{ny_to_uk_str(t["exit_time"], "%a %d %b %H:%M")} UK')
        if quiet and M.get('show_no_setup', True):
            lines.append('')
            lines.append('No setup')
            for e in quiet:
                reason = e['ev'].get('reason', '') if M.get('show_reasons', True) else ''
                lines.append(f'{ic("▫️", "·")} {e["pair"]}' + (f' – {reason}' if reason else ''))
        msgs.append('\n'.join(lines))
        d = pd.Timestamp(day).date()
        if M.get('weekly_summary', True) and d.weekday() == 4:
            wk = [t for t in st['trades'] if t['status'] == 'closed' and
                  d - timedelta(days=4) <= pd.Timestamp(t['exit_time']).date() <= d + timedelta(days=1)]
            pending_summaries.append(summary(f'{ic("🗓️", "")} Week ending {d.strftime("%d %b")}'.strip(), wk))
        nxt = d + timedelta(days=1)
        while nxt.weekday() >= 5:
            nxt += timedelta(days=1)
        if M.get('monthly_summary', True) and nxt.month != d.month:
            mo = [t for t in st['trades'] if t['status'] == 'closed' and pd.Timestamp(t['exit_time']).strftime('%Y-%m') == d.strftime('%Y-%m')]
            pending_summaries.append(summary(f'{ic("📅", "")} {d.strftime("%B %Y")}'.strip(), mo))
        if pending_summaries and day != str(days[-1]):
            msgs.extend(pending_summaries)
            pending_summaries = []

    tail = []
    op = [t for t in st['trades'] if t['status'] == 'open']
    if M.get('show_open_trades', True) and op:
        tail.append(f'Open: ' + ', '.join(f'{t["pair"]} {t["side"]} (since {pd.Timestamp(t["session"]).strftime("%d %b")})' for t in op))
    if M.get('show_running_total', True):
        cl = [t for t in st['trades'] if t['status'] == 'closed']
        if cl:
            R = np.array([t['R'] for t in cl])
            tail.append(f'Running total: {len(cl)} trade{"s" if len(cl) != 1 else ""} · {int((R > 0).sum())}W/{int((R <= 0).sum())}L · {rtxt(float(R.sum()))}')
        else:
            tail.append('Running total: no closed trades yet')
    if tail and msgs:
        msgs[-1] += '\n\n' + '\n'.join(tail)
    elif tail and closed:
        msgs.append('\n'.join(tail))
    msgs.extend(pending_summaries)

    return msgs


def send_telegram(msgs, cfg):
    tok, chat = os.environ.get('TELEGRAM_BOT_TOKEN'), os.environ.get('TELEGRAM_CHAT_ID')
    if not cfg['messages'].get('telegram', True) or not tok or not chat:
        for m in msgs:
            print('--- message (not sent) ---\n' + m)
        return
    for m in msgs:
        r = requests.post(f'https://api.telegram.org/bot{tok}/sendMessage',
                          data={'chat_id': chat, 'text': m[:4000], 'disable_web_page_preview': True}, timeout=30)
        if r.status_code != 200:
            print('Telegram error', r.status_code, r.text[:300])


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test-message', action='store_true', help='send a test Telegram message and exit')
    args = ap.parse_args()
    cfg = load_config()
    if args.test_message:
        send_telegram(['✅ CRT tracker test message. Telegram is set up correctly.'], cfg)
        return
    token = os.environ.get('OANDA_TOKEN')
    if not token:
        sys.exit('OANDA_TOKEN secret is missing')
    st = load_state(cfg)
    first_run = st['started'] is None
    now_utc = pd.Timestamp.now(tz=UTC).floor('min') - pd.Timedelta(minutes=1)
    if os.environ.get('CRT_NOW'):  # testing only
        now_utc = pd.Timestamp(os.environ['CRT_NOW'], tz=UTC)
    days = sessions_to_process(st, cfg, now_utc)
    open_tr = [t for t in st['trades'] if t['status'] == 'open']
    if not days and not open_tr:
        print('Nothing to process yet.')
        if first_run:
            st['started'] = str(now_utc)
            save_state(st)
            send_telegram(build_messages(st, cfg, [], [], True), cfg)
        return
    starts = [ny_to_utc(session_times(d, cfg['strategy'])[0]) - pd.Timedelta(hours=1) for d in days[:1]]
    starts += [ny_to_utc(pd.Timestamp(t['checked_to'])) for t in open_tr]
    start_utc = min(starts) if starts else now_utc - pd.Timedelta(days=1)
    src = Oanda(token, live=cfg.get('oanda_live_data', False))
    data = {p: src.load(p, start_utc, now_utc) for p in cfg['pairs']}
    events = process(st, cfg, data, days, None)
    msgs = build_messages(st, cfg, events, days, first_run)
    if first_run:
        st['started'] = str(now_utc)
    save_state(st)
    send_telegram(msgs, cfg)


if __name__ == '__main__':
    main()
