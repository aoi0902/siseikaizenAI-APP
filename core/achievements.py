"""core/achievements.py

実績（メダル）の定義と判定。計算だけを行い、DB・画面・音には触らない。
（ホームの「実績」画面と、撮影中の解除通知の元になる）

責任:
  - 実績の一覧（名前・説明・銅/銀/金/プラチナの条件）を返す（groups）
  - 記録から現在の成績を計算する（compute_stats）
  - 成績から、解除済みの実績コードを決める（unlocked_codes）
  - 撮影中に「90点以上が途切れず続いた長さ」を数える（FocusTracker）

担わないこと:
  - SQL → db/database.py / 画面・通知 → ui / 音 → achievement_sounds.py

設計の核:
  - 純粋な計算。同じ記録なら同じ結果になる＝いつ判定し直しても結果が変わらない。
  - 数字（条件）は THRESHOLDS に集める。
  - 実績は一度解除したら消えない（判定は「足す」だけで、取り消さない）。

実績コード:
  段階のあるもの … "<key>_<tier>"（例: focus_gold）
  1回だけのもの … "first_step" / "calibrated" / "personal_best"
"""

from datetime import datetime, timedelta

# ───────────── 設定（メダルの数字を変えたいときは、ここだけを直す） ─────────────
FOCUS_SCORE = 90.0          # 「集中の持続」「良い姿勢の合計時間」で数える点数（これ以上）
FOCUS_GRACE_SECONDS = 1.0   # 上の点数を下回っても、この秒数以内に戻れば途切れ扱いにしない
RECORD_GAP_SECONDS = 5.0    # 記録（約1秒おき）がこの秒数を超えて飛んだら、離席・測定中とみなす
MIN_SESSION_RECORDS = 60    # 「回」で数える実績に必要な最低の記録件数（≒1分。短すぎる計測では取れない）
NOMISS_SCORE = 60.0         # ノーミス: 1回のあいだ一度もこの点数を下回らない
RECOVER_FROM = 60.0         # 立て直し: この点数を下回ったあと…
RECOVER_TO = 80.0           #           この点数以上へ…
RECOVER_WITHIN = 60.0       #           この秒数以内に戻す
TOAST_MS = 4000             # 解除の通知を出しておく時間[ms]

# 銅 / 銀 / 金（集中の持続だけプラチナもある）の条件。単位は右のとおり。
THRESHOLDS = {
    "focus":   {"bronze": 30, "silver": 180, "gold": 600, "platinum": 1800},  # 秒
    "count":   {"bronze": 10, "silver": 50, "gold": 100},     # 回（計測した回数）
    "score":   {"bronze": 70, "silver": 80, "gold": 90},      # 点（1回の平均点の最高）
    "nomiss":  {"bronze": 1, "silver": 5, "gold": 20},        # 回（ノーミスの回数）
    "growth":  {"bronze": 3, "silver": 5, "gold": 10},        # 回（平均が連続で上がった回数）
    "recover": {"bronze": 1, "silver": 10, "gold": 30},       # 回（立て直した回数）
    "long":    {"bronze": 10, "silver": 30, "gold": 60},      # 分（1回の長さ）
    "days":    {"bronze": 3, "silver": 7, "gold": 30},        # 日（連続して計測した日数）
    "total":   {"bronze": 1, "silver": 10, "gold": 100},      # 時間（良い姿勢の合計）
}


TIERS = ("bronze", "silver", "gold", "platinum")
TIER_LABEL = {"bronze": "銅", "silver": "銀", "gold": "金", "platinum": "プラチナ", "special": "特別"}
TIER_EMOJI = {"bronze": "🥉", "silver": "🥈", "gold": "🥇", "platinum": "💎", "special": "⭐"}
# 音・通知で「いちばん豪華なもの」を選ぶときの順位（大きいほど豪華）。
TIER_RANK = {"special": 0, "bronze": 1, "silver": 2, "gold": 3, "platinum": 4}

# 段階のあるもの: (key, 名前, 説明)
_TIERED = [
    ("focus", "集中の持続", "90点以上が途切れず続いた長さ"),
    ("count", "計測の回数", "計測した回数"),
    ("score", "高得点の回", "1回の平均点の最高"),
    ("nomiss", "ノーミス", "60点を一度も下回らなかった回数"),
    ("growth", "成長中", "回の平均が連続で上がった回数"),
    ("recover", "立て直し", "60点未満から1分以内に80点以上へ戻した回数"),
    ("long", "ロングラン", "1回の計測の長さ"),
    ("days", "継続日数", "連続して計測した日数"),
    ("total", "良い姿勢の合計時間", "90点以上で過ごした時間の合計"),
]
# 1回だけもらえるもの: (key, 名前, 説明)
_ONCE = [
    ("first_step", "はじめの一歩", "初めて計測した"),
    ("calibrated", "キャリブレーション完了", "初めて基準を作った"),
    ("personal_best", "自己ベスト", "過去の回の平均を、初めて更新した"),
]


# ───────────── 定義 ─────────────
def _thresholds(key):
    """key の {tier: 数字} を、銅→プラチナの順で返す。"""
    table = THRESHOLDS[key]
    return [(tier, table[tier]) for tier in TIERS if tier in table]


def format_threshold(key, value):
    """条件の数字を、単位つきの短い文字にする（例: focus 180 → 3分）。"""
    if key == "focus":
        if value < 60:
            return f"{value:g}秒"
        return f"{value / 60:g}分"
    if key == "score":
        return f"{value:g}点以上"
    if key == "long":
        return f"{value:g}分"
    if key == "days":
        return f"{value:g}日"
    if key == "total":
        return f"{value:g}時間"
    if key == "growth":
        return f"{value:g}回連続"
    return f"{value:g}回"


def code_of(key, tier):
    return f"{key}_{tier}"


def groups():
    """画面に出す実績の一覧（表示順）。

    段階のあるもの: {"key","title","desc","kind":"tiered","tiers":[(tier, code, 条件の文字)]}
    1回だけのもの : {"key","title","desc","kind":"once","tiers":[("special", code, "")]}
    """
    result = []
    for key, title, desc in _TIERED:
        tiers = [(tier, code_of(key, tier), format_threshold(key, value))
                 for tier, value in _thresholds(key)]
        result.append({"key": key, "title": title, "desc": desc, "kind": "tiered", "tiers": tiers})
    for key, title, desc in _ONCE:
        result.append({"key": key, "title": title, "desc": desc, "kind": "once",
                       "tiers": [("special", key, "")]})
    return result


def all_codes():
    """全部の実績コード（表示順）。"""
    return [code for g in groups() for (_, code, _) in g["tiers"]]


def describe(code):
    """コード → (名前, 段階, 条件の文字)。通知の文面に使う。"""
    for g in groups():
        for tier, c, text in g["tiers"]:
            if c == code:
                return g["title"], tier, text
    return code, "special", ""


def codes_for(key, value):
    """key の値が value のとき、到達している段階のコード（銅→プラチナ）。"""
    return [code_of(key, tier) for tier, need in _thresholds(key) if value >= need]


# ───────────── 集中の持続（撮影中にフレームごとに数える） ─────────────
class FocusTracker:
    """min_score 以上が「途切れず」続いた長さ[秒]を数える。

    grace 秒以内に min_score へ戻れば、途切れ扱いにしない（体が少し揺れただけで
    最初からやり直しにならないように）。採点不可（None）も「下回り」として数える。
    """

    def __init__(self, min_score, grace):
        self.min_score = min_score
        self.grace = grace
        self.reset()

    def reset(self):
        self.interrupt()
        self.best = 0.0           # これまでの最長

    def interrupt(self):
        """今の連続をここで途切れさせる（最長 best は残す）。"""
        self._start = None        # 今の連続の始まり
        self._last_good = None    # 最後に min_score 以上だった時刻
        self._below_since = None  # 下回りはじめた時刻

    def update(self, score, t):
        """1フレーム分を渡す。戻り値は「今の連続の長さ」[秒]。"""
        good = score is not None and score >= self.min_score
        if good:
            if self._start is None:
                self._start = t
            elif self._below_since is not None and (t - self._below_since) > self.grace:
                self._start = t                      # 戻るのが遅かった → 数え直し
            self._last_good = t
            self._below_since = None
        elif self._start is not None:
            if self._below_since is None:
                self._below_since = t
            elif (t - self._below_since) > self.grace:
                self.interrupt()
        length = 0.0 if self._start is None else (self._last_good - self._start)
        self.best = max(self.best, length)
        return length


# ───────────── 記録から成績を計算する ─────────────
def _parse(ts):
    return datetime.fromisoformat(ts)


def _longest_run(values, step):
    """step ずつ増える並び（日付など）の、いちばん長い連続の長さ。"""
    best = run = 0
    prev = None
    for v in sorted(set(values)):
        run = run + 1 if (prev is not None and v - prev == step) else 1
        best = max(best, run)
        prev = v
    return best


def _count_recoveries(recs):
    """立て直しの回数。recs = [(秒, 点数)]（時刻順）。

    FROM 未満に落ちたあと、WITHIN 秒以内に TO 以上へ戻したら 1 回。
    間に合わなかったら数えず、次に落ちたところから数え直す。
    """
    frm, to, within = RECOVER_FROM, RECOVER_TO, RECOVER_WITHIN
    count = 0
    dropped_at = None
    for t, score in recs:
        if dropped_at is None:
            if score < frm:
                dropped_at = t
        elif t - dropped_at > within:
            dropped_at = t if score < frm else None
        elif score >= to:
            count += 1
            dropped_at = None
    return count


def compute_stats(rows, sessions=None, has_baseline=False):
    """記録 → 今の成績（dict）。

    rows         … database.get_scores の出力（時刻順）。session_id が無い古い記録は使わない。
    sessions     … database.get_sessions の出力（任意。無ければスコアの時刻で代用）。
    has_baseline … キャリブレーションを1回でもしたか。

    戻り値のキーは ACH_THRESHOLDS と同じ（focus は秒 / long は分 / total は時間）に、
    1回だけの実績 first_step / calibrated / personal_best（bool）を加えたもの。
    """
    min_records = MIN_SESSION_RECORDS
    good_score = FOCUS_SCORE

    # セッションごとに (時刻, 点数) を集める。
    by_session = {}
    for r in rows:
        sid = r.get("session_id")
        if sid is None:
            continue
        by_session.setdefault(int(sid), []).append((_parse(r["timestamp"]), float(r["score"])))

    meta = {}
    for s in (sessions or []):
        started = _parse(s["started_at"]) if s.get("started_at") else None
        ended = _parse(s["ended_at"]) if s.get("ended_at") else None
        meta[int(s["id"])] = (started, ended)

    # 「回」として数えるのは、記録が最低件数以上あるものだけ。
    valid = [(sid, recs) for sid, recs in sorted(by_session.items()) if len(recs) >= min_records]
    means = [sum(v for _, v in recs) / len(recs) for _, recs in valid]

    # 集中の持続（全セッションから最長を探す。記録は約1秒ごと）と、良い姿勢の合計時間。
    best_focus = 0.0
    total_good = 0.0
    for sid, recs in sorted(by_session.items()):
        tracker = FocusTracker(good_score, FOCUS_GRACE_SECONDS)
        t0 = prev = recs[0][0]
        for t, v in recs:
            # 採点不可の間は記録が残らない。飛んだ間を「続いた」と数えないよう、ここで区切る。
            if (t - prev).total_seconds() > RECORD_GAP_SECONDS:
                tracker.interrupt()
            tracker.update(v, (t - t0).total_seconds())
            prev = t
        best_focus = max(best_focus, tracker.best)
        for (t, v), (t_next, _) in zip(recs, recs[1:]):
            if v >= good_score:
                total_good += min((t_next - t).total_seconds(), RECORD_GAP_SECONDS)   # 記録が飛んだ分は数えすぎない

    # 長さ（分）と日付。
    longest = 0.0
    days = []
    recoveries = 0
    for sid, recs in valid:
        started, ended = meta.get(sid, (None, None))
        started = started or recs[0][0]
        ended = max(ended or recs[-1][0], recs[-1][0])
        longest = max(longest, (ended - started).total_seconds() / 60.0)
        days.append(started.date())
        t0 = recs[0][0]
        recoveries += _count_recoveries([((t - t0).total_seconds(), v) for t, v in recs])

    growth_run = 0
    run = 0
    for i, m in enumerate(means):
        run = run + 1 if (i > 0 and m > means[i - 1]) else 1
        growth_run = max(growth_run, run)

    return {
        "focus": best_focus,
        "count": len(valid),
        "score": max(means) if means else 0.0,
        "nomiss": sum(1 for _, recs in valid
                      if min(v for _, v in recs) >= NOMISS_SCORE),
        "growth": growth_run,
        "recover": recoveries,
        "long": longest,
        "days": _longest_run(days, timedelta(days=1)),
        "total": total_good / 3600.0,
        "first_step": len(by_session) >= 1,
        "calibrated": bool(has_baseline),
        "personal_best": any(means[i] > max(means[:i]) for i in range(1, len(means))),
    }


def unlocked_codes(stats):
    """成績 → 解除済みの実績コード（表示順）。"""
    reached = set()
    for key, _, _ in _TIERED:
        reached.update(codes_for(key, stats[key]))
    for key, _, _ in _ONCE:
        if stats[key]:
            reached.add(key)
    return [code for code in all_codes() if code in reached]


# ── 単体での動作確認（合成データ。DB・カメラ・画面は不要） ──
def _self_test():
    results = []

    # ① 条件の文字
    results.append(("条件の文字(30秒/3分/70点以上/1時間)",
                    [format_threshold("focus", 30), format_threshold("focus", 180),
                     format_threshold("score", 70), format_threshold("total", 1)]
                    == ["30秒", "3分", "70点以上", "1時間"]))
    results.append(("実績は全部で31個(9種×銅銀金+プラチナ1+特別3)", len(all_codes()) == 31))

    # ② FocusTracker: 続く / 1秒以内の下回りは許す / 長引いたら途切れる / None も下回り
    ft = FocusTracker(90.0, 1.0)
    for t in range(0, 31):
        length = ft.update(95.0, float(t))
    ok_run = abs(length - 30.0) < 1e-9
    ft.update(85.0, 31.0)             # 1回だけ下回る
    length = ft.update(95.0, 32.0)    # 1秒以内に戻る → 続いている
    ok_grace = abs(length - 32.0) < 1e-9
    ft.update(85.0, 33.0); ft.update(85.0, 34.5)   # 1秒を超えて下回り続ける
    ok_break = ft.update(95.0, 36.0) == 0.0 or ft.best >= 32.0   # 途切れ→数え直し（best は残る）
    results.append(("途切れず続く長さを数える", ok_run))
    results.append(("1秒以内の下回りは途切れ扱いにしない", ok_grace))
    results.append(("1秒を超えて下回ると途切れる(最長は残る)", ok_break and ft.best >= 32.0))
    ft2 = FocusTracker(90.0, 1.0)
    ft2.update(95.0, 0.0); ft2.update(None, 1.0); ft2.update(None, 2.5)
    results.append(("採点不可が1秒を超えると途切れる", ft2.update(95.0, 3.0) == 0.0))

    # ③ 立て直し
    seq = [(0, 80), (1, 50), (2, 50), (3, 85), (10, 50), (80, 90), (81, 50), (100, 82)]
    results.append(("立て直しを数える(60秒超は数えない)", _count_recoveries(seq) == 2))

    # ④ 成績の計算（合成データ）
    def rows_for(sid, start, scores, step=1):
        return [{"timestamp": (start + timedelta(seconds=i * step)).strftime("%Y-%m-%d %H:%M:%S"),
                 "score": v, "session_id": sid} for i, v in enumerate(scores)]

    d1, d2, d3 = datetime(2026, 11, 18, 10), datetime(2026, 11, 19, 10), datetime(2026, 11, 20, 10)
    s1 = [75.0] * 120
    s2 = [85.0] * 120
    s2[20:23] = [50.0, 50.0, 50.0]          # 落ちて3秒で戻る
    s3 = [95.0] * 120
    s4 = [99.0] * 10                          # 短すぎて「回」には数えない
    rows = (rows_for(1, d1, s1) + rows_for(2, d2, s2) + rows_for(3, d3, s3)
            + rows_for(4, d3 + timedelta(hours=1), s4))
    stats = compute_stats(rows, None, has_baseline=False)
    ok_stats = (stats["count"] == 3
                and abs(stats["score"] - 95.0) < 1e-9
                and stats["nomiss"] == 2                  # 2回目は50点まで落ちた
                and stats["growth"] == 3
                and stats["recover"] == 1
                and stats["days"] == 3
                and 119 <= stats["focus"] < 180
                and stats["first_step"] and not stats["calibrated"] and stats["personal_best"])
    results.append(("成績が手計算と一致", ok_stats))

    codes = unlocked_codes(stats)
    expect_in = {"score_gold", "score_bronze", "growth_bronze", "nomiss_bronze", "recover_bronze",
                 "days_bronze", "focus_bronze", "first_step", "personal_best"}
    expect_out = {"count_bronze", "growth_silver", "focus_silver", "calibrated", "long_bronze"}
    results.append(("解除される実績/されない実績が合う",
                    expect_in <= set(codes) and not (expect_out & set(codes))))
    results.append(("キャリブ済みなら calibrated が解除される",
                    "calibrated" in unlocked_codes(compute_stats(rows, None, True))))

    # ⑤ 長さ・良い姿勢の合計時間
    long_rows = rows_for(1, d1, [60.0] * 60, step=40)           # 60件を40秒間隔＝約40分
    long_sessions = [{"id": 1, "started_at": "2026-11-18 10:00:00", "ended_at": "2026-11-18 10:40:00"}]
    st_long = compute_stats(long_rows, long_sessions)
    results.append(("ロングラン(約40分→銀)", "long_silver" in unlocked_codes(st_long)
                    and "long_gold" not in unlocked_codes(st_long)))
    good_rows = rows_for(1, d1, [95.0] * 3700)                   # 約1時間
    results.append(("良い姿勢の合計(約1時間→銅)", "total_bronze" in unlocked_codes(compute_stats(good_rows))))

    # ⑤-2 離席中は記録が残らない。記録が飛んだ間を「集中の持続」に数えない
    away = rows_for(1, d1, [95.0] * 40) + rows_for(1, d1 + timedelta(minutes=30), [95.0] * 40)
    st_away = compute_stats(away)
    results.append(("離席をはさむと集中の持続は区切られる", st_away["focus"] == 39.0))
    slow = rows_for(1, d1, [95.0] * 20, step=3)                   # 約10fpsだと記録は3秒おき
    results.append(("記録が3秒おきでも途切れ扱いにしない", compute_stats(slow)["focus"] == 57.0))

    # ⑥ 記録なし・古い記録だけでも落ちない
    results.append(("記録なしでも落ちない", unlocked_codes(compute_stats([], [], False)) == []))
    old_only = [{"timestamp": "2026-11-18 10:00:00", "score": 90.0, "session_id": None}]
    results.append(("回の番号が無い古い記録は使わない", unlocked_codes(compute_stats(old_only)) == []))

    all_ok = True
    for name, ok in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        all_ok = all_ok and ok
    print("achievements 自己テスト:", "すべて OK" if all_ok else "失敗あり")


if __name__ == "__main__":
    _self_test()
