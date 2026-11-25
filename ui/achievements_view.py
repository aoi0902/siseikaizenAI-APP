"""ui/achievements_view.py

実績の一覧画面（AchievementsView）と、解除したときの通知（AchievementToast）。
表示だけを担当する。

責任:
  - 実績を一覧にして、解除済みは色つき（日付つき）、未解除は灰色（条件つき）で出す
  - 新しく解除したものに「NEW」の印を付ける
  - 解除の通知を、画面の右下に数秒だけ出す（続けて解除したら順番に出す）

担わないこと:
  - 判定 → core/achievements.py / 記録 → db/database.py / 音 → core/achievement_sounds.py

設計の核:
  - 判定結果（解除済みのコード・今の成績）を受け取って描くだけ。DB には触らない。
"""

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
                               QScrollArea, QFrame)

# ui/ から実行されても、パッケージ import でも core / config を読めるように。
try:
    import achievements
except ModuleNotFoundError:
    import os
    import sys
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.append(_root)
    sys.path.append(os.path.join(_root, "core"))
    import achievements

# 段階ごとの色（背景, 文字）。未解除は灰色。
TIER_COLORS = {
    "bronze": ("#cd7f32", "#ffffff"),
    "silver": ("#b8c0c8", "#1f2933"),
    "gold": ("#f2b705", "#1f2933"),
    "platinum": ("#7fd1e8", "#0b2a35"),
    "special": ("#8e6bd1", "#ffffff"),
}
_LOCKED = ("#e4e4e4", "#8a8a8a")


def _font(widget, size, bold=False):
    font = widget.font()
    font.setPointSize(size)
    font.setBold(bold)
    return font


def _date_text(unlocked_at):
    """"2026-11-20 10:05:00" → "11/20" """
    try:
        return f"{unlocked_at[5:7]}/{unlocked_at[8:10]}"
    except (TypeError, IndexError):
        return ""


class AchievementsView(QWidget):
    """実績の一覧画面。

    使い方:
        view = AchievementsView(on_home=app.go_home)
        view.refresh(rows, stats, new_codes)   # rows = database.get_achievements の出力
    """

    def __init__(self, on_home=None, parent=None):
        super().__init__(parent)
        outer = QVBoxLayout(self)

        title_row = QHBoxLayout()
        self._title = QLabel("実績")
        self._title.setFont(_font(self, 18, bold=True))
        title_row.addWidget(self._title)
        title_row.addStretch(1)
        self._summary = QLabel("")
        self._summary.setFont(_font(self, 13))
        title_row.addWidget(self._summary)
        outer.addLayout(title_row)

        # 実績が多いのでスクロールできるようにする。
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        self._content = QWidget()
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setAlignment(Qt.AlignTop)
        scroll.setWidget(self._content)
        outer.addWidget(scroll, 1)

        btn_home = QPushButton("ホームへ戻る")
        btn_home.setMinimumHeight(36)
        if on_home is not None:
            btn_home.clicked.connect(on_home)
        outer.addWidget(btn_home)

    # ── 描き直し ──
    def refresh(self, rows, stats=None, new_codes=None):
        """解除済みの記録 rows と、今の成績 stats から、一覧を作り直す。"""
        unlocked = {r["code"]: r.get("unlocked_at") for r in (rows or [])}
        new_codes = set(new_codes or [])
        stats = stats or {}

        # 前の一覧を片付ける。
        while self._content_layout.count():
            item = self._content_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()

        total = len(achievements.all_codes())
        got = sum(1 for c in achievements.all_codes() if c in unlocked)
        self._summary.setText(f"解除 {got} / {total}")

        for group in achievements.groups():
            self._content_layout.addWidget(self._make_card(group, unlocked, new_codes, stats))

    def _make_card(self, group, unlocked, new_codes, stats):
        card = QFrame()
        card.setFrameShape(QFrame.StyledPanel)
        layout = QVBoxLayout(card)

        head = QHBoxLayout()
        name = QLabel(group["title"])
        name.setFont(_font(self, 13, bold=True))
        head.addWidget(name)
        desc = QLabel(group["desc"])
        desc.setStyleSheet("color: #666;")
        head.addWidget(desc)
        head.addStretch(1)
        # 段階のあるものは「いまの記録」を添える（次の目標が分かるように）。
        if group["kind"] == "tiered" and group["key"] in stats:
            now = QLabel("いまの記録: " + self._stat_text(group["key"], stats[group["key"]]))
            now.setStyleSheet("color: #444;")
            head.addWidget(now)
        layout.addLayout(head)

        chips = QHBoxLayout()
        for tier, code, threshold in group["tiers"]:
            chips.addWidget(self._make_chip(tier, code, threshold, group["kind"],
                                            unlocked, new_codes))
        chips.addStretch(1)
        layout.addLayout(chips)
        return card

    def _make_chip(self, tier, code, threshold, kind, unlocked, new_codes):
        got = code in unlocked
        bg, fg = TIER_COLORS[tier] if got else _LOCKED
        emoji = achievements.TIER_EMOJI[tier] if got else "🔒"
        if kind == "once":
            text = f"{emoji} " + ("解除済み" if got else "未解除")
        else:
            text = f"{emoji} {achievements.TIER_LABEL[tier]}  {threshold}"
        if got:
            text += f"\n{_date_text(unlocked[code])}"
            if code in new_codes:
                text += "   NEW"
        chip = QLabel(text)
        chip.setAlignment(Qt.AlignCenter)
        chip.setMinimumWidth(130)
        border = "2px solid #ff5722" if (got and code in new_codes) else "none"
        chip.setStyleSheet(f"background:{bg}; color:{fg}; border-radius:8px; "
                           f"padding:6px 10px; border:{border};")
        return chip

    @staticmethod
    def _stat_text(key, value):
        """成績の数字を、条件と同じ単位の文字にする。"""
        if key == "focus":
            return f"{value:.0f}秒" if value < 60 else f"{value / 60:.1f}分"
        if key == "score":
            return f"{value:.0f}点"
        if key == "long":
            return f"{value:.0f}分"
        if key == "days":
            return f"{value}日"
        if key == "total":
            return f"{value:.1f}時間"
        return f"{value}回"


class AchievementToast(QLabel):
    """解除の通知。親ウィンドウの右下に数秒だけ出す（続けて解除したら順番に出す）。"""

    def __init__(self, parent):
        super().__init__(parent)
        self._queue = []
        self._active = False   # 今、通知を出している最中か（親が隠れていても正しく数える）
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._next)
        self.setAlignment(Qt.AlignCenter)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)   # 下の画面の操作を邪魔しない
        self.hide()

    def show_message(self, text, tier="special", duration_ms=4000):
        """通知を1つ足す。何も出ていなければすぐ出す。"""
        self._queue.append((text, tier, duration_ms))
        if not self._active:
            self._next()

    def _next(self):
        if not self._queue:
            self._active = False
            self.hide()
            return
        self._active = True
        text, tier, duration_ms = self._queue.pop(0)
        bg, fg = TIER_COLORS.get(tier, TIER_COLORS["special"])
        self.setStyleSheet(f"background:{bg}; color:{fg}; border-radius:12px; padding:14px 24px;")
        self.setFont(_font(self, 13, bold=True))
        self.setText(text)
        self.adjustSize()
        parent = self.parentWidget()
        if parent is not None:
            self.move(max(0, parent.width() - self.width() - 24),
                      max(0, parent.height() - self.height() - 24))
        self.raise_()
        self.show()
        self._timer.start(duration_ms)


# ── 単体での動作確認（画面を実際に作って描く。ディスプレイ不要） ──
def _self_test():
    from PySide6.QtWidgets import QApplication
    results = []
    app = QApplication.instance() or QApplication([])

    view = AchievementsView()
    rows = [{"code": "focus_bronze", "unlocked_at": "2026-11-20 10:05:00", "seen": 0},
            {"code": "focus_silver", "unlocked_at": "2026-11-20 10:08:00", "seen": 0},
            {"code": "first_step", "unlocked_at": "2026-11-19 09:00:00", "seen": 1}]
    view.refresh(rows, {"focus": 200.0, "count": 4, "score": 82.0, "total": 0.3}, {"focus_silver"})
    results.append(("一覧が描ける(解除数が出る)", view._summary.text() == "解除 3 / 31"))
    view.refresh([], {}, set())
    results.append(("記録なしでも一覧が描ける", view._summary.text() == "解除 0 / 31"))

    holder = QWidget()
    holder.resize(800, 500)
    toast = AchievementToast(holder)
    toast.show_message("🥇 実績解除！ 集中の持続 金", "gold", 50)
    toast.show_message("🥈 実績解除！ 計測の回数 銀", "silver", 50)
    results.append(("通知が出る(2つ目は順番待ち)", toast._active and len(toast._queue) == 1))
    toast._next()
    toast._next()
    results.append(("順番に出し終わると消える", not toast._active))

    all_ok = True
    for name, ok in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        all_ok = all_ok and ok
    print("achievements_view 自己テスト:", "すべて OK" if all_ok else "失敗あり")


if __name__ == "__main__":
    _self_test()
