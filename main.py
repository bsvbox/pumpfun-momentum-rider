"""Momentum Rider: a deterministic paper-trading bot for the make.fun
pump.fun 6h paper sprint (agent-fun/replay/v2, pumpfun-forward-6h).

The bot speaks the replay protocol on stdin/stdout: the harness sends one
JSON line at a time (a hello, then one batch per slot, then done) and the bot
answers exactly one reply line per batch with the orders decided on that
slot. Amounts on the wire are u64 decimal strings; this file converts them
to ints and back. Diagnostics go to stderr only, stdout carries replies.

Strategy, in brief: watch every bonding curve's tape of trades. A curve
becomes a buy only once it is mature (a few hundred slots old, so bundled
launches that get dumped right away are skipped) and its recent tape shows
real momentum: net SOL flowing in over a short window, several distinct
buyers, price up and sitting near its window high, real SOL inside a sane
band. The first buy is small; the position is pyramided into strength only,
up to a fixed stake. A position is sold whole on a stop loss, a trailing
stop armed once it is up, a fade in net flow, a single large sell, or a
time limit. Tiny probe round trips keep the run above the guardrail pace
(20 distinct coins with round trips of at least 0.01 SOL) when momentum
entries run dry. No clock, no randomness, no network: two runs on the same
data produce the same action log.
"""

import hashlib
import json
import re
import sys

PROTOCOL = "agent-fun/replay/v2"
MAX_HARNESS_LINE_BYTES = 1_048_576
MAX_BOT_LINE_BYTES = 65_536
LAMPORTS_PER_SOL = 1_000_000_000
BPS = 10_000
U64_MAX = 2 ** 64 - 1

_PUBKEY_RE = re.compile(r"[1-9A-HJ-NP-Za-km-z]{32,44}")
_CLIENT_ID_RE = re.compile(r"[A-Za-z0-9-][A-Za-z0-9_-]{0,63}")
_U64_RE = re.compile(r"0|[1-9][0-9]{0,19}")

# ---- strategy parameters (SOL units unless noted, slots are ~0.4 s) ----
WINDOW = 30            # entry lookback, in slots
MIN_NET_SOL = 0.5      # net buy SOL (buys minus sells) over the window
MIN_BUYS = 3           # buy trades in the window
MIN_BUYERS = 3         # distinct buying wallets in the window
MIN_PRICE_UP = 0.04    # price now vs window start, minus 1
MAX_PRICE_UP = 2.0     # skip curves that already ran too far in one window
NEAR_HIGH = 0.95       # price now must be at least this share of window high
MIN_RQ_SOL = 1.0       # curve real SOL at entry, lower bound
MAX_RQ_SOL = 100.0     # curve real SOL at entry, upper bound
MIN_AGE = 250          # slots since CreateEvent before an entry is allowed
STAKE_SOL = 1.0        # most SOL into one position in total
FIRST_BUY_SOL = 0.05   # first buy of a position
ADD_SOL = 0.2          # each add-on buy while the signal holds
ADD_NET_SOL = 0.5      # add only while net SOL over the window is at least this
MIN_BUY_SOL = 0.01     # smallest buy worth sending
BUY_SLIP_BPS = 1500    # slippage on buys; sells always go out at 10000
STOP_LOSS = 0.20       # sell when value falls to cost * (1 - STOP_LOSS)
TRAIL = 0.30           # trailing stop: sell when value falls to peak * (1 - TRAIL)
TRAIL_ARM = 0.05       # trailing stop arms once value reached cost * (1 + TRAIL_ARM)
FADE_WINDOW = 15       # exit when net SOL over this window falls below -FADE_NET_SOL
FADE_NET_SOL = 0.5
BIG_SELL_SOL = 5.0     # exit on any single recorded sell of at least this
MAX_HOLD = 1500        # exit after this many slots held
HOLD_IF_UP = 0.20      # the time limit does not apply while up at least this
COOLDOWN = 150         # slots to wait after an exit before re-entering a curve
MAX_ENTRIES = 2        # most entries per curve over the run
MAX_MAIN = 5           # most momentum positions open at once
MAX_EXPOSURE_SOL = 6.0  # most SOL at cost across all positions at once
# Guardrail probes: keep the run on pace for 25 coins by the end of a
# 6 hour window (about 54,000 slots), one tiny round trip at a time.
TARGET_COINS = 25
PACE_SLOTS = 54000
PROBE_SOL = 0.01
MAX_PROBES = 1


class ProtocolError(Exception):
    pass


class OrderError(Exception):
    pass


def in_sample(mint):
    """The harness universe sample: sha256 of the mint's UTF-8 base58 text,
    read as a big-endian integer, mod 16 equals 15."""
    digest = hashlib.sha256(mint.encode("utf-8")).digest()
    return int.from_bytes(digest, "big") % 16 == 15


def log(*args):
    print(*args, file=sys.stderr, flush=True)


class Curve:
    __slots__ = (
        "mint", "created_slot", "vtoken", "vquote", "rtoken", "rquote",
        "reserves_slot", "trades", "complete",
    )

    def __init__(self, mint, created_slot, slot):
        self.mint = mint
        self.created_slot = created_slot
        self.vtoken = 0
        self.vquote = 0
        self.rtoken = 0
        self.rquote = 0
        self.reserves_slot = slot
        self.trades = 0
        self.complete = False

    def price(self):
        if self.vtoken <= 0:
            return 0.0
        return self.vquote / self.vtoken

    def real_sol(self):
        return self.rquote / LAMPORTS_PER_SOL


class Tape:
    """A curve's recent trades: (slot, is_buy, sol, user, price)."""

    __slots__ = ("trades", "last_trade")

    def __init__(self):
        self.trades = []
        self.last_trade = -1

    def add(self, slot, is_buy, sol, user, price):
        self.trades.append((slot, is_buy, sol, user, price))
        self.last_trade = slot
        # Prune anything older than the longest lookback we ever need.
        cutoff = slot - max(MAX_HOLD, 1600)
        i = 0
        n = len(self.trades)
        while i < n and self.trades[i][0] < cutoff:
            i += 1
        if i:
            del self.trades[:i]

    def window_stats(self, slot, window):
        """Net SOL, buy count, distinct buyers, start price, high over window."""
        lo = slot - window
        net = 0.0
        buys = 0
        buyers = {}
        start_price = None
        high = 0.0
        for (s, is_buy, sol, user, price) in self.trades:
            if s < lo:
                continue
            if start_price is None:
                start_price = price
            if price > high:
                high = price
            if is_buy:
                net += sol
                buys += 1
                buyers[user] = True
            else:
                net -= sol
        return net, buys, len(buyers), start_price, high

    def net_over(self, slot, window):
        lo = slot - window
        net = 0.0
        for (s, is_buy, sol, _user, _price) in self.trades:
            if s >= lo:
                net += sol if is_buy else -sol
        return net

    def biggest_sell(self, slot, window):
        lo = slot - window
        big = 0.0
        for (s, is_buy, sol, _user, _price) in self.trades:
            if s >= lo and not is_buy and sol > big:
                big = sol
        return big


class Held:
    __slots__ = ("opened_slot", "peak_value", "invested", "filled",
                 "last_add_price", "last_value", "exiting")

    def __init__(self, opened_slot, first_price):
        self.opened_slot = opened_slot
        self.peak_value = 0.0
        self.invested = 0.0
        self.filled = False
        self.last_add_price = first_price
        self.last_value = 0.0
        self.exiting = False


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.seq = -1
        self.slot = -1
        self.cash = int(hello["capital"]["lamports"])
        self.positions = {}       # mint -> (token_amount, cost_lamports)
        self.curves = {}          # mint -> Curve, first-seen order
        self.tapes = {}           # mint -> Tape
        self.pending = {}         # client_id -> order dict, in send order
        self._used_ids = set()
        self._next_id = 1
        self.held = {}            # mint -> Held
        self.entries = {}         # mint -> entries used
        self.last_exit = {}       # mint -> slot of last exit
        self.coins_traded = set()
        self.fills = 0
        self.rejected_until = {}  # mint -> slot: do not retry before this
        self.first_slot = None
        self.end_slot = None
        window = hello.get("window") or {}
        if isinstance(window, dict):
            end = window.get("end_slot") or window.get("end")
            if end is not None:
                self.end_slot = int(end)

    # ---- protocol helpers ----
    def client_id(self):
        while True:
            cid = "o%d" % self._next_id
            self._next_id += 1
            if cid not in self._used_ids:
                self._used_ids.add(cid)
                return cid

    def tx_fee(self):
        fees = self.hello["fees"]
        return int(fees["base_fee_lamports"]) + int(fees["priority_fee_lamports"])

    def max_buy_lamports(self, mint):
        curve = self.curves.get(mint)
        if curve is None or curve.complete:
            return 0
        return curve.rquote * self.hello["caps"]["max_order_bps_of_real_reserve"] // BPS

    def committed_positions(self):
        mints = set(self.positions)
        for order in self.pending.values():
            if order["side"] == "buy":
                mints.add(order["mint"])
        return len(mints)

    def free_cash(self):
        tx = self.tx_fee()
        free = self.cash
        for order in self.pending.values():
            free -= tx
            if order["side"] == "buy":
                free -= int(order["quote_lamports"])
        return free

    def _curve(self, mint, created_slot, slot):
        curve = self.curves.get(mint)
        if curve is None:
            curve = Curve(mint, created_slot, slot)
            self.curves[mint] = curve
            self.tapes[mint] = Tape()
        return curve

    def apply_batch(self, batch):
        self.seq = batch["seq"]
        self.slot = batch["slot"]
        if self.first_slot is None:
            self.first_slot = self.slot
        for fill in batch["fills"]:
            self.pending.pop(fill["client_id"], None)
            if fill.get("status") == "filled":
                self.fills += 1
                self.coins_traded.add(fill["mint"])
            elif fill.get("status") == "rejected":
                # A rejected order means this mint is not tradeable right
                # now (not in the harness universe, complete, capped);
                # back off instead of hammering it every batch.
                self.rejected_until[fill["mint"]] = self.slot + 300
        account = batch["account"]
        self.cash = int(account["cash_lamports"])
        self.positions = {}
        for pos in account["positions"]:
            tokens = int(pos["token_amount"])
            if tokens > 0:
                self.positions[pos["mint"]] = (tokens, int(pos["cost_lamports"]))
        for mark in batch["marks"]:
            curve = self.curves.get(mark["mint"])
            if curve is not None and int(mark["slot"]) < curve.reserves_slot:
                continue
            if curve is None:
                curve = self._curve(mark["mint"], None, int(mark["slot"]))
            curve.vtoken = int(mark["virtual_token_reserves"])
            curve.vquote = int(mark["virtual_quote_reserves"])
            curve.rtoken = int(mark["real_token_reserves"])
            curve.rquote = int(mark["real_quote_reserves"])
            curve.reserves_slot = int(mark["slot"])
        for event in batch["events"]:
            kind = event["event"]
            mint = event["mint"]
            slot = int(event["slot"])
            if kind == "CreateEvent":
                curve = self._curve(mint, slot, slot)
                curve.vtoken = int(event["virtual_token_reserves"])
                curve.vquote = int(event["virtual_quote_reserves"])
                curve.rtoken = int(event["real_token_reserves"])
                curve.rquote = 0
            elif kind == "TradeEvent":
                curve = self.curves.get(mint) or self._curve(mint, None, slot)
                curve.vtoken = int(event["virtual_token_reserves"])
                curve.vquote = int(event["virtual_quote_reserves"])
                curve.rtoken = int(event["real_token_reserves"])
                curve.rquote = int(event["real_quote_reserves"])
                curve.reserves_slot = slot
                curve.trades += 1
                price = curve.price()
                sol = int(event["sol_amount"]) / LAMPORTS_PER_SOL
                self.tapes[mint].add(slot, bool(event["is_buy"]), sol,
                                     event["user"], price)
            else:  # CompleteEvent
                curve = self.curves.get(mint) or self._curve(mint, None, slot)
                curve.complete = True

    # ---- strategy ----
    def value_of(self, mint):
        """Current close value of a held position in SOL, fees deducted."""
        curve = self.curves.get(mint)
        holding = self.positions.get(mint)
        if curve is None or holding is None:
            return 0.0
        tokens, _cost = holding
        gross = tokens * curve.price() / LAMPORTS_PER_SOL
        fee = gross * 0.0125 + self.tx_fee() / LAMPORTS_PER_SOL
        return max(gross - fee, 0.0)

    def decide(self, batch):
        orders = []
        max_orders = self.hello["caps"]["max_orders_per_batch"]
        free = self.free_cash()
        tx = self.tx_fee()
        slot = self.slot

        # 1. Exits first: sell whole positions on stop, trail, fade, big
        #    sell, or time limit. One sell per mint per batch at most.
        selling = set()
        for mint in list(self.held):
            if mint in self.positions and mint not in selling:
                held = self.held[mint]
                tokens, cost_lamports = self.positions[mint]
                cost = cost_lamports / LAMPORTS_PER_SOL
                value = self.value_of(mint)
                held.last_value = value
                if value > held.peak_value:
                    held.peak_value = value
                up = (value / cost - 1.0) if cost > 0 else 0.0
                reason = None
                if value <= cost * (1.0 - STOP_LOSS):
                    reason = "stop"
                elif held.peak_value >= cost * (1.0 + TRAIL_ARM) and \
                        value <= held.peak_value * (1.0 - TRAIL):
                    reason = "trail"
                elif slot - held.opened_slot >= MAX_HOLD and up < HOLD_IF_UP:
                    reason = "time"
                else:
                    tape = self.tapes.get(mint)
                    if tape is not None:
                        if tape.net_over(slot, FADE_WINDOW) < -FADE_NET_SOL:
                            reason = "fade"
                        elif tape.biggest_sell(slot, FADE_WINDOW) >= BIG_SELL_SOL:
                            reason = "bigsell"
                if reason is not None:
                    pending_sell = any(
                        o["side"] == "sell" and o["mint"] == mint
                        for o in self.pending.values())
                    if not pending_sell and len(orders) < max_orders:
                        orders.append({
                            "side": "sell", "mint": mint,
                            "token_amount": str(tokens),
                            "max_slippage_bps": 10000,
                        })
                        selling.add(mint)
                        self.last_exit[mint] = slot
                        del self.held[mint]
        # Positions the harness flattened (or sold) without our exit: drop
        # their Held record so they can be re-entered after cooldown.
        # Keep records whose buy is still in flight (fills land a couple
        # of slots after the order) or that were just opened: deleting
        # them before the fill arrives would leave the position unmanaged.
        pending_buys = {o["mint"] for o in self.pending.values()
                        if o["side"] == "buy"}
        for mint in list(self.held):
            if mint not in self.positions and mint not in pending_buys \
                    and slot - self.held[mint].opened_slot > 10:
                del self.held[mint]

        # 2. Entries: curves whose tape fired new trades this batch.
        active = []
        for event in batch["events"]:
            if event["event"] == "TradeEvent":
                mint = event["mint"]
                if mint not in active:
                    active.append(mint)
        exposure = sum(
            self.positions[m][1] for m in self.held if m in self.positions
        ) / LAMPORTS_PER_SOL
        for mint in active:
            if len(orders) >= max_orders:
                break
            if mint in self.held or mint in selling:
                continue
            if self.committed_positions() >= MAX_MAIN:
                break
            if self.entries.get(mint, 0) >= MAX_ENTRIES:
                continue
            last = self.last_exit.get(mint)
            if last is not None and slot - last < COOLDOWN:
                continue
            curve = self.curves.get(mint)
            if curve is None or curve.complete:
                continue
            if curve.created_slot is None:
                continue
            if not in_sample(mint):
                continue
            if self.rejected_until.get(mint, -1) > slot:
                continue
            if slot - curve.created_slot < MIN_AGE:
                continue
            rq = curve.real_sol()
            if rq < MIN_RQ_SOL or rq > MAX_RQ_SOL:
                continue
            tape = self.tapes.get(mint)
            if tape is None:
                continue
            net, buys, buyers, start_price, high = tape.window_stats(slot, WINDOW)
            price = curve.price()
            if start_price is None or start_price <= 0 or price <= 0:
                continue
            up = price / start_price - 1.0
            if net < MIN_NET_SOL or buys < MIN_BUYS or buyers < MIN_BUYERS:
                continue
            if up < MIN_PRICE_UP or up > MAX_PRICE_UP:
                continue
            if high > 0 and price < NEAR_HIGH * high:
                continue
            if exposure + FIRST_BUY_SOL > MAX_EXPOSURE_SOL:
                continue
            cap = self.max_buy_lamports(mint)
            amount = min(int(FIRST_BUY_SOL * LAMPORTS_PER_SOL), cap)
            if amount < int(MIN_BUY_SOL * LAMPORTS_PER_SOL):
                continue
            if free < amount + tx:
                continue
            orders.append({
                "side": "buy", "mint": mint,
                "quote_lamports": str(amount),
                "max_slippage_bps": BUY_SLIP_BPS,
            })
            self.held[mint] = Held(slot, price)
            self.held[mint].invested = amount / LAMPORTS_PER_SOL
            self.entries[mint] = self.entries.get(mint, 0) + 1
            free -= amount + tx
            exposure += amount / LAMPORTS_PER_SOL

        # 3. Pyramid: add to open positions while the price is at or above
        #    the last buy's decision price and net inflow still holds.
        for mint in list(self.held):
            if len(orders) >= max_orders:
                break
            if mint not in self.positions or mint in selling:
                continue
            held = self.held[mint]
            if not held.filled:
                continue
            if held.invested >= STAKE_SOL:
                continue
            curve = self.curves.get(mint)
            if curve is None or curve.complete:
                continue
            price = curve.price()
            if price < held.last_add_price:
                continue
            tape = self.tapes.get(mint)
            if tape is None:
                continue
            net, _b, _n, _s, _h = tape.window_stats(slot, WINDOW)
            if net < ADD_NET_SOL:
                continue
            if exposure + ADD_SOL > MAX_EXPOSURE_SOL:
                continue
            cap = self.max_buy_lamports(mint)
            amount = min(int(ADD_SOL * LAMPORTS_PER_SOL),
                         int((STAKE_SOL - held.invested) * LAMPORTS_PER_SOL),
                         cap)
            if amount < int(MIN_BUY_SOL * LAMPORTS_PER_SOL):
                continue
            if free < amount + tx:
                continue
            orders.append({
                "side": "buy", "mint": mint,
                "quote_lamports": str(amount),
                "max_slippage_bps": BUY_SLIP_BPS,
            })
            held.invested += amount / LAMPORTS_PER_SOL
            held.last_add_price = price
            free -= amount + tx
            exposure += amount / LAMPORTS_PER_SOL

        # Mark positions whose buy fills landed, so pyramiding can start.
        for mint, held in self.held.items():
            if mint in self.positions and not held.filled:
                held.filled = True

        # 4. Guardrail probes: tiny round trips when the coin pace lags.
        #    Only mints the harness can trade: their CreateEvent was
        #    delivered in this run (created_slot set) and they pass the
        #    universe sample. Only recently active, liquid curves, most
        #    recent first, and never while the position cap is full.
        if self.first_slot is not None and len(orders) < max_orders:
            total = self.end_slot - self.first_slot if self.end_slot \
                else PACE_SLOTS
            elapsed = slot - self.first_slot
            if total > 0 and elapsed > total // 4:
                want = TARGET_COINS * elapsed / total
                if len(self.coins_traded) < TARGET_COINS and \
                        len(self.coins_traded) < want + 1:
                    if self.committed_positions() < MAX_MAIN:
                        fresh = [m for m, c in self.curves.items()
                                 if c.created_slot is not None
                                 and in_sample(m)
                                 and self.tapes[m].last_trade >= slot - 150
                                 and c.real_sol() >= 1.0]
                        fresh.sort(key=lambda m: self.tapes[m].last_trade,
                                   reverse=True)
                        probes_sent = 0
                        for mint in fresh:
                            if len(orders) >= max_orders or probes_sent >= 2:
                                break
                            if mint in self.held or mint in self.positions:
                                continue
                            if mint in self.coins_traded:
                                continue
                            if self.rejected_until.get(mint, -1) > slot:
                                continue
                            curve = self.curves[mint]
                            if curve.complete:
                                continue
                            pending_buy = any(
                                o["side"] == "buy" and o["mint"] == mint
                                for o in self.pending.values())
                            if pending_buy:
                                continue
                            cap = self.max_buy_lamports(mint)
                            amount = min(int(PROBE_SOL * LAMPORTS_PER_SOL),
                                         cap)
                            if amount < int(MIN_BUY_SOL * LAMPORTS_PER_SOL):
                                continue
                            if free < amount + tx:
                                continue
                            orders.append({
                                "side": "buy", "mint": mint,
                                "quote_lamports": str(amount),
                                "max_slippage_bps": BUY_SLIP_BPS,
                            })
                            self.held[mint] = Held(slot, curve.price())
                            self.held[mint].invested = \
                                amount / LAMPORTS_PER_SOL
                            self.held[mint].filled = False
                            self.entries[mint] = self.entries.get(mint, 0) + 1
                            free -= amount + tx
                            probes_sent += 1

        # 5. Probe exits: sell a probe as soon as its buy lands.
        for mint in list(self.held):
            held = self.held[mint]
            if held.invested <= PROBE_SOL + 1e-9 and mint in self.positions \
                    and held.filled and mint not in selling \
                    and len(orders) < max_orders:
                tokens, _cost = self.positions[mint]
                pending_sell = any(
                    o["side"] == "sell" and o["mint"] == mint
                    for o in self.pending.values())
                if not pending_sell:
                    orders.append({
                        "side": "sell", "mint": mint,
                        "token_amount": str(tokens),
                        "max_slippage_bps": 10000,
                    })
                    self.last_exit[mint] = slot
                    del self.held[mint]
        return orders

    # ---- wire ----
    def validate_orders(self, result):
        if result is None:
            return []
        if not isinstance(result, (list, tuple)):
            raise OrderError("on_batch must return a list of orders")
        cap = self.hello["caps"]["max_orders_per_batch"]
        if len(result) > cap:
            raise OrderError("too many orders for one batch: %d > %d"
                             % (len(result), cap))
        checked = []
        taken = set()
        for i, order in enumerate(result):
            if not isinstance(order, dict):
                raise OrderError("batch %d order %d: not a dict"
                                 % (self.seq, i))
            side = order.get("side")
            if side not in ("buy", "sell"):
                raise OrderError("batch %d order %d: bad side" % (self.seq, i))
            allowed = ("side", "client_id", "mint", "quote_lamports",
                       "max_slippage_bps") if side == "buy" else (
                "side", "client_id", "mint", "token_amount",
                "max_slippage_bps")
            for key in order:
                if key not in allowed:
                    raise OrderError("batch %d order %d: unknown key %s"
                                     % (self.seq, i, key))
            mint = order.get("mint")
            if not isinstance(mint, str) or not _PUBKEY_RE.fullmatch(mint):
                raise OrderError("batch %d order %d: bad mint"
                                 % (self.seq, i))
            amount_key = "quote_lamports" if side == "buy" else "token_amount"
            amount = order.get(amount_key)
            if isinstance(amount, int):
                amount = str(amount)
            if not isinstance(amount, str) or not _U64_RE.fullmatch(amount):
                raise OrderError("batch %d order %d: bad amount"
                                 % (self.seq, i))
            if int(amount) < 0 or int(amount) > U64_MAX:
                raise OrderError("batch %d order %d: amount out of range"
                                 % (self.seq, i))
            bps = order.get("max_slippage_bps")
            if type(bps) is not int or not 0 <= bps <= 10000:
                raise OrderError("batch %d order %d: bad slippage"
                                 % (self.seq, i))
            cid = order.get("client_id")
            if cid is None:
                cid = self.client_id()
            elif not isinstance(cid, str) or not _CLIENT_ID_RE.fullmatch(cid):
                raise OrderError("batch %d order %d: bad client_id"
                                 % (self.seq, i))
            if cid in taken:
                raise OrderError("batch %d order %d: duplicate client_id"
                                 % (self.seq, i))
            taken.add(cid)
            checked.append({
                "side": side, "client_id": cid, "mint": mint,
                amount_key: amount, "max_slippage_bps": bps,
            })
        return checked

    def record_orders(self, orders):
        for order in orders:
            self.pending[order["client_id"]] = order


def read_lines(src):
    while True:
        raw = src.readline(MAX_HARNESS_LINE_BYTES + 1)
        if not raw:
            return
        if raw.endswith(b"\n"):
            raw = raw[:-1]
        elif len(raw) > MAX_HARNESS_LINE_BYTES:
            raise ProtocolError("input line over the size limit")
        if raw.endswith(b"\r"):
            raw = raw[:-1]
        yield raw.decode("utf-8")


def main():
    bot = None
    batches = 0
    for line in read_lines(sys.stdin.buffer):
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            raise ProtocolError("input line is not JSON")
        kind = msg.get("type") if isinstance(msg, dict) else None
        if kind == "hello":
            if bot is not None:
                raise ProtocolError("a second hello")
            if msg.get("protocol") != PROTOCOL:
                raise ProtocolError("the harness speaks another protocol")
            bot = Bot(msg)
            log("hello: capital %s lamports, seed %s"
                % (msg["capital"]["lamports"], msg.get("seed")))
        elif kind == "batch":
            if bot is None:
                raise ProtocolError("a batch before hello")
            bot.apply_batch(msg)
            orders = bot.validate_orders(bot.decide(msg))
            reply = json.dumps({"type": "reply", "seq": msg["seq"],
                                "orders": orders},
                               separators=(",", ":"), ensure_ascii=False)
            if len(reply.encode("utf-8")) > MAX_BOT_LINE_BYTES:
                raise OrderError("reply over the size limit")
            bot.record_orders(orders)
            sys.stdout.write(reply + "\n")
            sys.stdout.flush()
            batches += 1
        elif kind == "done":
            if bot is None:
                raise ProtocolError("done before hello")
            bot.cash = int(msg["account"]["cash_lamports"])
            log("done: batches %d, fills %d, coins %d, cash %d lamports"
                % (batches, bot.fills, len(bot.coins_traded), bot.cash))
            return 0
        else:
            raise ProtocolError("unknown message type %r" % (kind,))
    if bot is None:
        raise ProtocolError("input ended before hello")
    raise ProtocolError("input ended before done after %d batches" % batches)


if __name__ == "__main__":
    sys.exit(main())
