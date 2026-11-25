"""core/achievement_sounds.py

実績を解除したときの「プルン」という音。音のファイルは用意せず、起動後に
プログラムで作って（数百ミリ秒の短い音）一時フォルダに置き、そこから鳴らす。

メダルごとに豪華になる:
  bronze   … やわらかい「プルン」を1回
  silver   … 2音（ド→ソ）
  gold     … 3音が上がっていき、最後に長く響く
  platinum … 5音が駆け上がって、きらきらと長く響く
  special  … 2音の「ピロン」（1回だけの実績）

担わないこと:
  - いつ鳴らすか → ui/app_window.py / 通知の見た目 → ui/achievements_view.py

設計の核:
  - 鳴らせない環境（スピーカー無し・非Windows等）でも例外を出さない（黙るだけ）。
  - Windows は標準の winsound で鳴らす（追加ライブラリ不要）。
"""

import math
import os
import sys
import tempfile
import wave

_RATE = 22050   # 1秒あたりのサンプル数（短い効果音なので低めで十分）


def _tone(freq, dur, vol=0.5, glide=0.0, sparkle=0.0):
    """やわらかい鐘のような1音のサンプル列を作る。

    freq … 音の高さ[Hz] / dur … 長さ[秒] / glide … 鳴らしはじめに上がっていく幅[Hz]
    sparkle … 高い倍音（きらきら感）の強さ
    """
    n = int(_RATE * dur)
    samples = []
    phase = 0.0
    for i in range(n):
        t = i / _RATE
        # はじめの数十ミリ秒だけ音程が上がる（「プルン」の丸い立ち上がり）。
        f = freq + glide * math.exp(-t / 0.04)
        phase += 2.0 * math.pi * f / _RATE
        env = min(1.0, t / 0.006) * math.exp(-4.5 * t / dur)    # 6msで立ち上がり、なめらかに減衰
        s = math.sin(phase) + 0.25 * math.sin(2 * phase) + 0.08 * math.sin(3 * phase)
        if sparkle:
            s += sparkle * math.sin(4 * phase) * math.exp(-8.0 * t / dur)
        samples.append(vol * env * s)
    return samples


def _mix(notes, total_dur):
    """(開始秒, サンプル列) を重ねて1本にし、割れないよう音量をそろえる。"""
    n = int(_RATE * total_dur)
    out = [0.0] * n
    for start, samples in notes:
        offset = int(_RATE * start)
        for i, v in enumerate(samples):
            if offset + i < n:
                out[offset + i] += v
    peak = max(1e-9, max(abs(v) for v in out))
    scale = min(1.0, 0.85 / peak)
    return [v * scale for v in out]


# 音階（Hz）: ド・ミ・ソ・高いド・高いミ など。
_C5, _D5, _E5, _G5, _C6, _E6 = 523.25, 587.33, 659.25, 783.99, 1046.50, 1318.51


def build_samples(kind):
    """kind（bronze / silver / gold / platinum / special）の音のサンプル列。"""
    if kind == "bronze":
        return _mix([(0.0, _tone(_C5, 0.28, glide=140))], 0.3)
    if kind == "silver":
        return _mix([(0.0, _tone(_D5, 0.26, glide=120)),
                     (0.13, _tone(_G5, 0.34, glide=140))], 0.5)
    if kind == "gold":
        return _mix([(0.0, _tone(_C5, 0.30, glide=120)),
                     (0.12, _tone(_E5, 0.30, glide=120)),
                     (0.24, _tone(_G5, 0.70, glide=140, sparkle=0.35))], 1.0)
    if kind == "platinum":
        return _mix([(0.00, _tone(_C5, 0.30, glide=120)),
                     (0.10, _tone(_E5, 0.30, glide=120)),
                     (0.20, _tone(_G5, 0.30, glide=120)),
                     (0.30, _tone(_C6, 0.40, glide=140, sparkle=0.3)),
                     (0.42, _tone(_E6, 1.00, glide=160, sparkle=0.5)),
                     (0.42, _tone(_C6, 1.00, vol=0.25, sparkle=0.3))], 1.5)
    # special（1回だけの実績）: 2音の「ピロン」
    return _mix([(0.0, _tone(_E5, 0.20, glide=100)),
                 (0.10, _tone(_C6, 0.36, glide=120))], 0.5)


def write_wav(path, kind):
    """kind の音を WAV ファイルとして書き出す。"""
    samples = build_samples(kind)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)          # 16bit
        w.setframerate(_RATE)
        w.writeframes(b"".join(int(max(-1.0, min(1.0, v)) * 32767).to_bytes(2, "little", signed=True)
                               for v in samples))


def _sound_dir():
    return os.path.join(tempfile.gettempdir(), "posture_ai_sounds")


def wav_path(kind):
    """音のファイルの場所。無ければここで作る。"""
    folder = _sound_dir()
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{kind}.wav")
    if not os.path.exists(path):
        write_wav(path, kind)
    return path


_effects = {}   # 非Windows用: 鳴らしている間、参照を持っておく


def play(kind):
    """kind の音を鳴らす。鳴らせなかったときは黙って False を返す（アプリは止めない）。"""
    try:
        path = wav_path(kind)
        if sys.platform == "win32":
            import winsound
            winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
            return True
        from PySide6.QtCore import QCoreApplication, QUrl
        if QCoreApplication.instance() is None:
            return False   # 画面（QApplication）が無いときは鳴らさない（無理に鳴らすと落ちる）
        from PySide6.QtMultimedia import QSoundEffect
        effect = _effects.get(kind)
        if effect is None:
            effect = QSoundEffect()
            effect.setSource(QUrl.fromLocalFile(path))
            _effects[kind] = effect
        effect.play()
        return True
    except Exception:
        return False


# ── 単体での動作確認（音は鳴らさず、作れているかだけ確かめる） ──
def _self_test():
    results = []
    lengths = {}
    for kind in ("bronze", "silver", "gold", "platinum", "special"):
        path = wav_path(kind)
        with wave.open(path, "rb") as w:
            lengths[kind] = w.getnframes() / w.getframerate()
            ok = w.getnchannels() == 1 and w.getsampwidth() == 2 and w.getnframes() > 0
        results.append((f"{kind}: 読み返せるWAVができる", ok))

    results.append(("メダルが上がるほど長く豪華になる",
                    lengths["bronze"] < lengths["silver"] < lengths["gold"] < lengths["platinum"]))
    peak = max(abs(v) for v in build_samples("platinum"))
    results.append(("音量が割れない(最大0.9以下)", peak <= 0.9))
    results.append(("鳴らせない環境でも例外を出さない", play("bronze") in (True, False)))

    all_ok = True
    for name, ok in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        all_ok = all_ok and ok
    print("achievement_sounds 自己テスト:", "すべて OK" if all_ok else "失敗あり")
    print("長さ[秒]:", {k: round(v, 2) for k, v in lengths.items()})


if __name__ == "__main__":
    _self_test()
