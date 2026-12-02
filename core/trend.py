"""core/trend.py

記録されたスコアから「その人の姿勢の傾向」を読み取り、フィードバック文を作る。
（ホーム画面の「傾向フィードバック」から好きなときに呼ばれる）

責任:
  - 直近 N 回の計測（撮影開始〜停止）の記録を集計し、傾向の「事実」を dict で返す（analyze）
  - 事実を config のテンプレートに当てはめて文章にする（render）

担わないこと:
  - SQL → db/database.py（get_scores の生データを受け取るだけ）
  - 表示 → ui/app_window.py
  - リアルタイムの助言 → advice.py（こちらは期間全体の傾向）

期間の切り方（日数ではなく回数）:
  - 「今の期間」＝直近 SESSIONS 回、「前の期間」＝その前の SESSIONS 回。
  - フィードバック画面のグラフと同じ回数（config.FEEDBACK_SESSIONS。無ければ10）を使うので、
    グラフと文章が同じ記録を見る。
  - 前の期間と比べるのは、前の期間も SESSIONS 回そろっているときだけ（回数が少ない人の
    「たまたま」で「よくなった/下がった」と言わないため）。
  - 回の番号（session_id）が無い古い記録は、グラフと同じく使わない。
  - 平均・崩れた割合・クセの割合は、記録1件ずつ（約1秒ずつ）で数える。長い回ほど重みが大きい。

設計の核:
  - 純粋関数。入力（記録の一覧・設定）だけで結果が決まる＝同じデータなら同じ文章。
  - 事実(analyze)と文章(render)を分ける。文言を変えても分析は触らない。
  - 崩れ方の内訳は「悪姿勢のときだけ」を数える（条件付き分布 P(原因 | 悪姿勢)）。
    平均をとると前に出た(−)と反った(＋)が打ち消し合って傾向が消えるため、
    1件ずつ「一番ずれた特徴と向き」を決めて、その頻度を数える。
  - 内訳列が NULL の過去データは、点数だけで出せる指標（平均・悪姿勢率・時間帯）にだけ使う。
"""

from datetime import datetime

import numpy as np
import pandas as pd

# core/ から実行されても、パッケージ import でも config を読めるように。
try:
    import config
except ModuleNotFoundError:
    import os
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import config

# 今の期間・前の期間に使う回数。フィードバック画面のグラフと同じ値にそろえる。
SESSIONS = getattr(config, "FEEDBACK_SESSIONS", 10)


def analyze(rows, now=None):
    """記録 → 傾向の事実 dict。

    rows … database.get_scores の出力
           [{"timestamp", "score", "session_id", "dev_<特徴名>"...}, ...]
    now  … 使わない（旧版との互換のために残している。呼び出し側を変えずに済ませるため）。

    戻り値（データ不足なら enough=False と件数だけ）:
      num_samples / num_sessions（今の期間の記録件数・回数）/ prev_sessions /
      mean_score / prev_mean_score(比較不可なら None) / bad_ratio /
      cause(内訳不足なら None) / worst_hour(比較不可なら None)
    """
    df = pd.DataFrame(rows)
    if df.empty or "session_id" not in df.columns:
        return {"enough": False, "num_samples": 0, "num_sessions": 0}
    # 回の番号が無い古い記録は使わない（グラフと同じ扱い）。
    df = df[df["session_id"].notna()].copy()
    if df.empty:
        return {"enough": False, "num_samples": 0, "num_sessions": 0}
    df["session_id"] = df["session_id"].astype(int)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # 古い順に並べた回のうち、直近 SESSIONS 回が「今の期間」、その前の SESSIONS 回が「前の期間」。
    ids = sorted(df["session_id"].unique())
    cur_ids = ids[-SESSIONS:]
    prev_ids = ids[-2 * SESSIONS:-SESSIONS]
    cur = df[df["session_id"].isin(cur_ids)]
    prev = df[df["session_id"].isin(prev_ids)]

    if len(cur) < config.TREND_MIN_SAMPLES:
        return {"enough": False, "num_samples": len(cur), "num_sessions": len(cur_ids)}

    # 前の期間と比べるのは、前の期間も回数・件数がそろっているときだけ。
    can_compare = len(prev_ids) == SESSIONS and len(prev) >= config.TREND_MIN_SAMPLES

    is_bad = cur["score"] < config.SCORE_WARN
    return {
        "enough": True,
        "num_samples": len(cur),
        "num_sessions": len(cur_ids),
        "prev_sessions": len(prev_ids),
        "mean_score": float(cur["score"].mean()),
        "prev_mean_score": float(prev["score"].mean()) if can_compare else None,
        "bad_ratio": float(is_bad.mean()),
        "cause": _main_cause(cur[is_bad]),
        "worst_hour": _worst_hour(cur),
    }


def _main_cause(bad):
    """悪姿勢の記録だけを見て、一番多い「崩れ方」(特徴, 向き) とその割合を返す。"""
    cols = [f"dev_{n}" for n in config.USE_FEATURES if f"dev_{n}" in bad.columns]
    if not cols:
        return None
    # 内訳が全部 NULL の行（内訳を記録する前の過去データ・体が一部しか映っていない）は除外。
    devs = bad[cols].astype(float).dropna(how="all")
    if len(devs) < config.TREND_MIN_CAUSE_SAMPLES:
        return None

    # 各行で |ずれ| が最大の特徴を選び、その符号で向きを決める（advice.suggest と同じ判定）。
    arr = devs.to_numpy()
    idx = np.nanargmax(np.abs(arr), axis=1)
    worst = arr[np.arange(len(arr)), idx]
    causes = pd.DataFrame({
        "feature": [cols[i][len("dev_"):] for i in idx],
        "direction": np.where(worst < 0, "low", "high"),
    })
    shares = causes.value_counts(normalize=True)  # 出現頻度 → 割合
    feature, direction = shares.idxmax()
    return {"feature": feature, "direction": direction,
            "share": float(shares.max()), "num_samples": len(devs)}


def _worst_hour(cur):
    """時刻(時)ごとの平均スコアが一番低い時間帯。比べる相手が無ければ None。"""
    g = cur.groupby(cur["timestamp"].dt.hour)["score"].agg(["mean", "count"])
    g = g[g["count"] >= config.TREND_MIN_HOUR_SAMPLES]  # 数件だけの時間帯で決めつけない
    if len(g) < 2:
        return None
    hour = g["mean"].idxmin()
    return {"hour": int(hour), "mean_score": float(g.loc[hour, "mean"])}


def render(facts):
    """事実 dict → フィードバック文（テンプレートに当てはめるだけ）。"""
    if not facts["enough"]:
        if facts.get("num_sessions", 0) == 0:
            return "まだデータが足りません（計測の記録がありません）。撮影してから生成してください。"
        return (f"まだデータが足りません（直近{facts['num_sessions']}回で {facts['num_samples']}"
                f" / {config.TREND_MIN_SAMPLES} 件）。もう少し計測してから生成してください。")

    n = facts["num_sessions"]
    mean = facts["mean_score"]
    lines = [f"直近{n}回の計測の平均スコアは {mean:.0f} 点です。"]

    prev = facts["prev_mean_score"]
    if prev is None:
        lines.append(f"（その前の{SESSIONS}回の記録がまだそろっていないため、比較はできません）")
    elif mean - prev >= 1:
        lines.append(f"その前の{SESSIONS}回より {mean - prev:.0f} 点よくなっています。")
    elif prev - mean >= 1:
        lines.append(f"その前の{SESSIONS}回より {prev - mean:.0f} 点下がっています。")
    else:
        lines.append(f"その前の{SESSIONS}回とほぼ同じです。")

    lines.append(f"記録した時間のうち {facts['bad_ratio']:.0%} が"
                 f"崩れた姿勢（{config.SCORE_WARN:.0f}点未満）でした。")

    cause = facts["cause"]
    if cause is not None:
        label, tip = config.TREND_CAUSES.get(
            (cause["feature"], cause["direction"]),
            (cause["feature"], config.ADVICE_DEFAULT_MESSAGE))
        lines.append(f"崩れたときに一番多いのは「{label}」です（崩れた時間の {cause['share']:.0%}）。")
        lines.append(f"→ {tip}")
    elif facts["bad_ratio"] > 0:
        lines.append("崩れ方の内訳は、記録がもう少したまると表示されます。")

    hour = facts["worst_hour"]
    if hour is not None:
        lines.append(f"時間帯では {hour['hour']}時台が一番低めです（平均 {hour['mean_score']:.0f} 点）。"
                     "この時間の前に休憩やストレッチを入れてみましょう。")

    return "\n".join(lines)


def generate(rows, now=None):
    """記録 → フィードバック文（ホーム画面から呼ぶ入口）。"""
    return render(analyze(rows, now))


# ── 単体での動作確認（合成データ。DB・カメラ不要） ──
def _self_test():
    global SESSIONS
    # モードに依存せず同じ検証ができるよう、横向きの設定に固定する（最後に戻す）。
    saved = (config.USE_FEATURES, config.TREND_CAUSES, SESSIONS)
    config.USE_FEATURES = ["neck_angle", "trunk_angle", "kyphosis_angle"]
    config.TREND_CAUSES = config._SIDE_TREND_CAUSES
    SESSIONS = 10
    try:
        def row(sid, hour, i, score, neck=None, kyph=None):
            return {"timestamp": f"2026-11-{10 + sid:02d} {hour:02d}:{i // 60:02d}:{i % 60:02d}",
                    "score": score, "session_id": sid, "dev_neck_angle": neck,
                    "dev_trunk_angle": None, "dev_kyphosis_angle": kyph}

        rows = []
        # 前の期間（1〜10回目）: 各30件・10時台・50点 → 300件、平均 50 点。
        for sid in range(1, 11):
            rows += [row(sid, 10, i, 50.0) for i in range(30)]
        # 今の期間（11〜20回目）: 各40件。
        for sid in range(11, 16):      # 11〜15回目: 10時台は良好 90点（200件）
            rows += [row(sid, 10, i, 90.0, neck=0.1, kyph=0.1) for i in range(40)]
        for sid in range(16, 19):      # 16〜18回目: 15時台は悪姿勢 40点・首が前（120件）
            rows += [row(sid, 15, i, 40.0, neck=-2.0, kyph=-0.5) for i in range(40)]
        rows += [row(19, 15, i, 40.0, neck=0.2, kyph=-1.8) for i in range(40)]   # 19回目: 猫背（40件）
        rows += [row(20, 15, i, 40.0) for i in range(40)]                         # 20回目: 内訳なし（40件）
        # 回の番号が無い古い記録（使わない）。
        old = [{"timestamp": "2026-10-01 09:00:00", "score": 5.0, "session_id": None,
                "dev_neck_angle": None, "dev_trunk_angle": None, "dev_kyphosis_angle": None}] * 500

        facts = analyze(rows + old)
        assert facts["enough"] and facts["num_samples"] == 400 and facts["num_sessions"] == 10, facts
        assert abs(facts["mean_score"] - 65.0) < 1e-9, facts          # (200*90 + 200*40) / 400
        assert abs(facts["prev_mean_score"] - 50.0) < 1e-9, facts     # 前の10回
        assert abs(facts["bad_ratio"] - 0.5) < 1e-9, facts            # 200 / 400
        cause = facts["cause"]
        assert (cause["feature"], cause["direction"]) == ("neck_angle", "low"), cause
        assert abs(cause["share"] - 0.75) < 1e-9 and cause["num_samples"] == 160, cause   # 内訳つき160件のうち120件
        assert facts["worst_hour"]["hour"] == 15, facts

        text = render(facts)
        assert "直近10回の計測の平均スコアは 65 点" in text, text
        assert "頭が前に出る" in text and "その前の10回より 15 点よくなっています" in text, text
        print(text)

        # 比較に使う「前の10回」がそろっていなければ、比較しない（11〜20回目だけなら前が無い）
        only_cur = [r for r in rows if r["session_id"] >= 11]
        f2 = analyze(only_cur)
        assert f2["enough"] and f2["prev_mean_score"] is None, f2
        assert "比較はできません" in render(f2)
        # 前が5回しかない（6〜20回目）でも比較しない
        f3 = analyze([r for r in rows if r["session_id"] >= 6])
        assert f3["prev_sessions"] == 5 and f3["prev_mean_score"] is None, f3

        # 回数が10回に満たなくても、記録が足りていれば、ある回数で分析する（グラフの「直近N回」と同じ）
        f4 = analyze([r for r in rows if r["session_id"] >= 13])      # 13〜20回目の8回・320件
        assert f4["enough"] and f4["num_sessions"] == 8, f4
        assert "直近8回" in render(f4)

        # データ不足 → 案内文。空・回の番号が無い記録だけでも落ちない。
        f5 = analyze(rows[:10])
        assert not f5["enough"] and "直近1回で 10 / 300 件" in render(f5), render(f5)
        assert "足りません" in generate([]) and "足りません" in generate(old)
        assert not analyze(old)["enough"] and analyze(old)["num_sessions"] == 0

        # 回数の設定を変えると、期間の切り方も変わる（5回なら今の期間は16〜20回目の200件で、件数不足）
        SESSIONS = 5
        f6 = analyze(rows)
        assert not f6["enough"] and f6["num_sessions"] == 5 and f6["num_samples"] == 200, f6
        print("trend 自己テスト: すべて OK")
    finally:
        config.USE_FEATURES, config.TREND_CAUSES, SESSIONS = saved


if __name__ == "__main__":
    _self_test()