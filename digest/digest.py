#!/usr/bin/env python3
"""ハイライト動画（ダイジェスト）自動生成ツール

動画ファイルを渡すと、音の盛り上がり（歓声・拍手・笑い声）と映像の動きを解析し、
盛り上がった場面を切り出して 1 本のダイジェスト動画にまとめます。

使い方の例:
    python digest.py 素材.mp4
    python digest.py 素材1.mp4 素材2.mp4 -o ダイジェスト.mp4 --length 90
    python digest.py 素材.mp4 --bgm 曲.mp3 --clip 5
    python digest.py 素材.mp4 --bgm 曲.mp3 --beat-sync --mute               # 曲の拍に合わせて切り替え
    python digest.py 素材.mp4 --save-list clips.json --analyze-only   # 場面リストだけ作る
    python digest.py --list clips.json -o 完成版.mp4                   # 手直ししたリストから作る

必要なもの: Python 3.9 以上, numpy, ffmpeg / ffprobe（PATH が通っていること）
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np

HOP = 0.5            # 解析の時間刻み（秒）
AUDIO_RATE = 8000    # 解析用の音声サンプリングレート
FRAME_W, FRAME_H = 64, 36  # 解析用に縮小するフレームサイズ


# --------------------------------------------------------------------------- #
# 共通
# --------------------------------------------------------------------------- #
def log(msg: str = "") -> None:
    print(msg, file=sys.stderr, flush=True)


def fmt_time(sec: float) -> str:
    sec = max(0.0, sec)
    m, s = divmod(sec, 60)
    h, m = divmod(int(m), 60)
    return f"{h:d}:{m:02d}:{s:04.1f}" if h else f"{m:d}:{s:04.1f}"


def require_ffmpeg() -> None:
    missing = [b for b in ("ffmpeg", "ffprobe") if shutil.which(b) is None]
    if missing:
        sys.exit(
            f"エラー: {', '.join(missing)} が見つかりません。\n"
            "  ffmpeg をインストールしてください:\n"
            "    Windows: winget install ffmpeg\n"
            "    Mac:     brew install ffmpeg\n"
            "    Linux:   sudo apt install ffmpeg"
        )


def run(cmd: list[str], cwd: str | None = None) -> None:
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, cwd=cwd)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", "replace").strip().splitlines()[-15:]
        sys.exit("エラー: ffmpeg が失敗しました\n  " + "\n  ".join(err))


@dataclass
class MediaInfo:
    path: str
    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool


def probe(path: str) -> MediaInfo:
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json",
         "-show_format", "-show_streams", path],
        capture_output=True,
    )
    if res.returncode != 0:
        sys.exit(f"エラー: {path} を読み込めません（動画ファイルですか？）")
    info = json.loads(res.stdout)
    streams = info.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    if video is None:
        sys.exit(f"エラー: {path} に映像がありません")
    audio = any(s.get("codec_type") == "audio" for s in streams)

    duration = float(info.get("format", {}).get("duration") or video.get("duration") or 0)
    fps = 30.0
    rate = video.get("avg_frame_rate") or video.get("r_frame_rate") or "30/1"
    try:
        num, den = rate.split("/")
        if float(den) > 0 and float(num) > 0:
            fps = float(num) / float(den)
    except ValueError:
        pass
    w, h = int(video.get("width", 1280)), int(video.get("height", 720))
    # 縦向き撮影（スマホ動画）の回転情報を反映
    rotation = 0
    for sd in video.get("side_data_list", []) or []:
        if "rotation" in sd:
            rotation = int(sd["rotation"])
    rotation = int(video.get("tags", {}).get("rotate", rotation))
    if abs(rotation) % 180 == 90:
        w, h = h, w
    return MediaInfo(path, duration, w, h, fps, audio)


# --------------------------------------------------------------------------- #
# 解析
# --------------------------------------------------------------------------- #
def _read_audio_rms(path: str, n_hops: int, out: dict) -> None:
    """HOP 秒ごとの音量 (dB) を求める"""
    hop_samples = int(AUDIO_RATE * HOP)
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1",
         "-ar", str(AUDIO_RATE), "-f", "s16le", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    values: list[float] = []
    chunk_bytes = hop_samples * 2 * 120  # 1 分ずつ読む
    rest = b""
    assert proc.stdout is not None
    while True:
        buf = proc.stdout.read(chunk_bytes)
        if not buf:
            break
        buf = rest + buf
        usable = len(buf) - len(buf) % (hop_samples * 2)
        rest = buf[usable:]
        if usable:
            a = np.frombuffer(buf[:usable], dtype=np.int16).astype(np.float32) / 32768.0
            a = a.reshape(-1, hop_samples)
            rms = np.sqrt(np.mean(a * a, axis=1) + 1e-10)
            values.extend((20 * np.log10(rms)).tolist())
    proc.wait()
    out["audio"] = np.array(values, dtype=np.float32)


def _read_motion(path: str, info: MediaInfo, out: dict) -> None:
    """HOP 秒ごとの映像の動き量と場面転換の強さを求める"""
    frame_bytes = FRAME_W * FRAME_H
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", path, "-an",
         "-vf", f"fps={1 / HOP},scale={FRAME_W}:{FRAME_H},format=gray",
         "-f", "rawvideo", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    motion: list[float] = []
    scene: list[float] = []
    prev = None
    prev_hist = None
    done = 0
    total = max(1, int(info.duration / HOP))
    assert proc.stdout is not None
    while True:
        buf = proc.stdout.read(frame_bytes * 120)
        if not buf:
            break
        n = len(buf) // frame_bytes
        frames = np.frombuffer(buf[: n * frame_bytes], dtype=np.uint8).reshape(n, FRAME_H, FRAME_W)
        for f in frames.astype(np.float32):
            hist = np.histogram(f, bins=32, range=(0, 256))[0] / f.size
            if prev is None:
                motion.append(0.0)
                scene.append(0.0)
            else:
                motion.append(float(np.mean(np.abs(f - prev))))
                scene.append(float(0.5 * np.sum(np.abs(hist - prev_hist))))
            prev, prev_hist = f, hist
        done += n
        out["progress"] = min(1.0, done / total)
    proc.wait()
    out["motion"] = np.array(motion, dtype=np.float32)
    out["scene"] = np.array(scene, dtype=np.float32)


def _robust_z(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    if mad < 1e-6:
        mad = np.std(x) + 1e-6
    return np.clip((x - med) / mad, -3.0, 6.0)


def _smooth(x: np.ndarray, seconds: float) -> np.ndarray:
    k = max(1, int(round(seconds / HOP)))
    if k <= 1 or x.size == 0:
        return x
    kernel = np.ones(k, dtype=np.float32) / k
    return np.convolve(x, kernel, mode="same")


@dataclass
class Analysis:
    info: MediaInfo
    score: np.ndarray   # HOP 秒ごとの盛り上がりスコア


def analyze(info: MediaInfo, w_audio: float, w_motion: float, w_scene: float) -> Analysis:
    n_hops = max(1, int(info.duration / HOP))
    out: dict = {"progress": 0.0}
    threads = [threading.Thread(target=_read_motion, args=(info.path, info, out))]
    if info.has_audio:
        threads.append(threading.Thread(target=_read_audio_rms, args=(info.path, n_hops, out)))
    for t in threads:
        t.start()
    name = Path(info.path).name
    while any(t.is_alive() for t in threads):
        threads[0].join(timeout=0.5)
        print(f"\r  解析中 {name}  {out['progress'] * 100:5.1f}%", end="", file=sys.stderr, flush=True)
    for t in threads:
        t.join()
    print(f"\r  解析完了 {name}          ", file=sys.stderr, flush=True)

    motion, scene = out["motion"], out["scene"]
    audio = out.get("audio")
    n = len(motion) if audio is None else min(len(motion), len(audio))
    n = max(n, 1)

    def fit(x):
        x = np.asarray(x if x is not None else [], dtype=np.float32)[:n]
        return np.pad(x, (0, n - len(x))) if len(x) < n else x

    motion, scene = fit(motion), fit(scene)
    score = np.zeros(n, dtype=np.float32)
    total_w = 0.0

    if audio is not None and np.ptp(fit(audio)) > 1.0:
        loud = _smooth(fit(audio), 1.5)
        # 急に大きくなる瞬間（歓声・拍手の立ち上がり）も評価
        rise = np.maximum(0.0, loud - np.concatenate([np.full(4, loud[0]), loud[:-4]]))
        score += w_audio * (0.7 * _robust_z(loud) + 0.3 * _robust_z(rise))
        total_w += w_audio
    if w_motion > 0:
        score += w_motion * _robust_z(_smooth(motion, 1.5))
        total_w += w_motion
    if w_scene > 0:
        score += w_scene * _robust_z(_smooth(scene, 1.0))
        total_w += w_scene
    if total_w > 0:
        score /= total_w
    return Analysis(info, _smooth(score, 2.0))


# --------------------------------------------------------------------------- #
# 場面選び
# --------------------------------------------------------------------------- #
@dataclass
class Clip:
    file: str
    start: float
    end: float
    score: float = 0.0
    text: str = ""   # このカットに出すテロップ
    peak: float | None = None  # 盛り上がりの瞬間（秒）。曲に合わせて長さを変えるときの基準

    @property
    def duration(self) -> float:
        return self.end - self.start


def select_clips(analyses: list[Analysis], target: float, clip_len: float,
                 min_gap: float, skip_head: float, skip_tail: float) -> list[Clip]:
    """スコアの高い場面から順に、合計が目標の長さになるまで選ぶ"""
    masks = []
    for a in analyses:
        m = np.ones(len(a.score), dtype=bool)
        head = int(skip_head / HOP)
        tail = int(skip_tail / HOP)
        m[:head] = False
        if tail:
            m[max(0, len(m) - tail):] = False
        masks.append(m)

    clips: list[Clip] = []
    total = 0.0
    used = [0] * len(analyses)
    while total < target - 0.25:
        # 素材が複数あるときは、まずどの素材からも最低 1 カットは入れる
        slots_left = (target - total) / clip_len
        uncovered = [k for k, m in enumerate(masks) if used[k] == 0 and m.any()]
        only = set(uncovered) if uncovered and len(uncovered) <= max(1, round(slots_left)) else None
        best = None
        for i, (a, m) in enumerate(zip(analyses, masks)):
            if not m.any() or (only is not None and i not in only):
                continue
            s = np.where(m, a.score, -np.inf)
            j = int(np.argmax(s))
            if best is None or s[j] > best[2]:
                best = (i, j, float(s[j]))
        if best is None or not np.isfinite(best[2]):
            break
        i, j, sc = best
        info = analyses[i].info
        length = min(clip_len, target - total) if target - total >= clip_len * 0.5 else clip_len
        length = min(length, info.duration)
        peak = j * HOP
        # 盛り上がりの瞬間がクリップの 6 割あたりに来るように（前振りを入れる）
        start = peak - length * 0.6
        start = max(0.0, min(start, info.duration - length))
        end = start + length
        clips.append(Clip(info.path, round(start, 2), round(end, 2), round(sc, 3), peak=round(peak, 2)))
        total += length
        used[i] += 1
        lo = max(0, int((start - min_gap) / HOP))
        hi = min(len(masks[i]), int(np.ceil((end + min_gap) / HOP)))
        masks[i][lo:hi] = False

    order = {a.info.path: k for k, a in enumerate(analyses)}
    clips.sort(key=lambda c: (order[c.file], c.start))
    return clips


# --------------------------------------------------------------------------- #
# 曲のビート検出（カットを拍に合わせて切り替えるため）
# --------------------------------------------------------------------------- #
BEAT_SR = 22050
BEAT_HOP = 256  # 約 11.6ms


@dataclass
class Beats:
    times: np.ndarray    # 拍の時刻（秒）
    downbeat: int        # 小節の頭になる拍の位置（0〜3）
    bpm: float
    song_len: float


def _onset_envelope(x: np.ndarray) -> np.ndarray:
    n_fft = 1024
    if len(x) < n_fft * 4:
        return np.zeros(0, dtype=np.float32)
    win = np.hanning(n_fft).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::BEAT_HOP]
    env = []
    prev = None
    for i in range(0, len(frames), 2048):  # メモリを抑えるため分割して処理
        mag = np.log1p(100 * np.abs(np.fft.rfft(frames[i:i + 2048] * win, axis=1))).astype(np.float32)
        if prev is not None:
            mag = np.vstack([prev, mag])
        d = np.maximum(0.0, np.diff(mag, axis=0)).sum(axis=1)
        env.append(d if prev is not None else np.concatenate([[0.0], d]))
        prev = mag[-1:]
    env = np.concatenate(env).astype(np.float32)
    # ゆっくりした音量変化を除いて「打撃の瞬間」だけ残す
    k = int(0.5 * BEAT_SR / BEAT_HOP)
    env = np.maximum(0.0, env - np.convolve(env, np.ones(k) / k, mode="same"))
    return env / (env.std() + 1e-9)


def detect_beats(path: str) -> Beats:
    res = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(BEAT_SR),
                          "-f", "f32le", "-"], capture_output=True)
    if res.returncode != 0:
        sys.exit(f"エラー: BGM {path} を読み込めません")
    x = np.frombuffer(res.stdout, dtype=np.float32)
    song_len = len(x) / BEAT_SR
    env = _onset_envelope(x)
    if env.size == 0 or not np.isfinite(env).all() or env.max() <= 0:
        sys.exit("エラー: BGM のリズムを検出できませんでした（短すぎるか無音です）")
    fr = BEAT_SR / BEAT_HOP

    # テンポ: 自己相関のピーク（60〜200 BPM, 120 BPM 付近を優先）
    lags = np.arange(int(fr * 60 / 200), int(fr * 60 / 60) + 1)
    e = env - env.mean()
    ac = np.array([np.dot(e[:-l], e[l:]) / (len(e) - l) for l in lags])
    bpm_of = 60 * fr / lags
    weight = np.exp(-0.5 * (np.log2(bpm_of / 120) / 0.9) ** 2)
    i = int(np.argmax(ac * weight))
    period = float(lags[i])
    if 0 < i < len(ac) - 1:  # 放物線補間で小数点以下まで
        a, b, c = ac[i - 1], ac[i], ac[i + 1]
        den = a - 2 * b + c
        if den != 0:
            period += 0.5 * (a - c) / den

    # 拍の位置: 動的計画法（テンポを保ちつつ打撃の強い所を通る）
    n = len(env)
    score = env.astype(np.float64).copy()
    back = np.full(n, -1)
    lo_off, hi_off = int(round(period * 0.5)), int(round(period * 2))
    for t in range(lo_off, n):
        a0 = max(0, t - hi_off)
        a1 = t - lo_off + 1
        if a1 <= a0:
            continue
        cand = np.arange(a0, a1)
        pen = -100.0 * np.log((t - cand) / period) ** 2
        j = int(np.argmax(score[a0:a1] + pen))
        if score[a0 + j] + pen[j] > 0:
            score[t] += score[a0 + j] + pen[j]
            back[t] = a0 + j
    t = int(np.argmax(score[max(0, n - int(period * 2)):]) + max(0, n - int(period * 2)))
    beats = []
    while t >= 0:
        beats.append(t)
        t = back[t]
    # 解析窓の分だけ早めに出るので補正
    beats = np.array(beats[::-1], dtype=np.float64) / fr + (1024 - BEAT_HOP) / BEAT_SR
    if len(beats) < 8:
        sys.exit("エラー: BGM のリズムを検出できませんでした")

    # 小節の頭: 4 拍ごとに見て、拍の直後の低音〜全体の音がいちばん強い位置
    k = int(BEAT_SR * 0.03)
    low = np.convolve(x, np.ones(k, dtype=np.float32) / k, mode="same")  # 簡易ローパス
    w = int(BEAT_SR * 0.12)
    energy = np.array([float(np.mean(low[int(b * BEAT_SR):int(b * BEAT_SR) + w] ** 2)) +
                       0.3 * float(np.mean(x[int(b * BEAT_SR):int(b * BEAT_SR) + w] ** 2))
                       for b in beats])
    strength = [energy[p::4].mean() if len(energy[p::4]) else 0 for p in range(4)]
    bpm = 60.0 * (len(beats) - 1) / float(beats[-1] - beats[0])
    return Beats(beats, int(np.argmax(strength)), bpm, song_len)


@dataclass
class BeatPlan:
    bgm_start: float           # 曲のどこから流すか（秒）
    title_len: float           # タイトル画面の長さ（--card のとき, 0 なら無し）
    cut_lens: list[float]      # 各カットの長さ
    ending_len: float          # エンディング画面の長さ


def plan_beats(beats: Beats, fps: float, beats_per_cut: int, length: float,
               title_card: bool, ending_card: bool, title_secs: float,
               bgm_start: float | None) -> BeatPlan:
    t = beats.times
    if bgm_start is None:
        i0 = beats.downbeat
    else:
        i0 = int(np.argmin(np.abs(t - bgm_start)))
    m0 = t[i0]
    # 拍の時刻を、映像のフレームの区切りに丸めてズレがたまらないようにする
    grid = [round((x - m0) * fps) / fps for x in t[i0::beats_per_cut]]
    cut_secs = beats_per_cut * 60.0 / beats.bpm

    def take(secs: float) -> int:  # 何区間ぶん使うか
        return max(1, int(round(secs / cut_secs)))

    pos = 0
    title_len = ending_len = 0.0
    if title_card:
        k = take(title_secs)
        if pos + k < len(grid):
            title_len = grid[pos + k] - grid[pos]
            pos += k
    end_k = take(title_secs) if ending_card else 0
    cut_lens = []
    # タイトル・エンディング画面も含めて --length に収める
    while pos + 1 + end_k < len(grid) and grid[pos + 1 + end_k] <= length + 1e-6:
        cut_lens.append(grid[pos + 1] - grid[pos])
        pos += 1
    if ending_card and pos + end_k < len(grid):
        ending_len = grid[pos + end_k] - grid[pos]
    return BeatPlan(m0, title_len, cut_lens, ending_len)


def fit_to_lengths(clips: list[Clip], lens: list[float]) -> list[Clip]:
    """各カットの長さを曲の拍に合わせて付け直す（盛り上がりの瞬間は残す）"""
    out = []
    infos: dict[str, float] = {}
    for c, d in zip(clips, lens):
        if c.file not in infos:
            infos[c.file] = probe(c.file).duration
        dur = infos[c.file]
        center = c.peak if c.peak is not None else c.start + c.duration * 0.6
        start = max(0.0, min(center - d * 0.6, dur - d))
        out.append(Clip(c.file, round(start, 3), round(start + d, 3), c.score, c.text, c.peak))
    return out


# --------------------------------------------------------------------------- #
# テロップ
# --------------------------------------------------------------------------- #
FONT_CANDIDATES = [
    # Windows
    "C:/Windows/Fonts/BIZ-UDGothicB.ttc", "C:/Windows/Fonts/YuGothB.ttc",
    "C:/Windows/Fonts/meiryob.ttc", "C:/Windows/Fonts/meiryo.ttc", "C:/Windows/Fonts/msgothic.ttc",
    # Mac
    "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    # Linux
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
    "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
]


def find_font(user_font: str | None) -> str:
    if user_font:
        if not os.path.exists(user_font):
            sys.exit(f"エラー: フォント {user_font} が見つかりません")
        return user_font
    for f in FONT_CANDIDATES:
        if os.path.exists(f):
            return f
    if shutil.which("fc-match"):
        res = subprocess.run(["fc-match", "-f", "%{file}", "sans:lang=ja"], capture_output=True, text=True)
        if res.returncode == 0 and os.path.exists(res.stdout.strip()):
            return res.stdout.strip()
    sys.exit("エラー: 日本語フォントが見つかりません。--font でフォントファイルを指定してください")


@dataclass
class Telop:
    text: str
    style: str      # "caption"（画面下）/ "title"（中央・大きめ）
    start: float    # カット内での表示開始（秒）
    end: float      # カット内での表示終了（秒）


class TelopWriter:
    """drawtext フィルタを組み立てる。

    フォントと文字はすべて作業フォルダ内のファイルにして相対パスで渡すので、
    Windows のドライブ名や日本語・記号を含む文字でもエスケープの心配がない。
    """

    def __init__(self, tmpdir: str, font: str, width: int, height: int, scale: float, box: bool):
        self.tmpdir = tmpdir
        self.w, self.h = width, height
        self.scale = scale
        self.box = box
        ext = Path(font).suffix.lower() or ".ttf"
        self.font = "font" + ext
        dst = os.path.join(tmpdir, self.font)
        try:
            os.symlink(os.path.abspath(font), dst)
        except (OSError, NotImplementedError):
            shutil.copyfile(font, dst)
        self.n = 0

    def _textfile(self, line: str) -> str:
        self.n += 1
        name = f"t{self.n:04d}.txt"
        with open(os.path.join(self.tmpdir, name), "w", encoding="utf-8") as f:
            f.write(line)
        return name

    def filters(self, t: Telop) -> list[str]:
        lines = [ln for ln in t.text.replace("\\n", "\n").splitlines() if ln.strip()]
        if not lines:
            return []
        short = min(self.w, self.h)
        if t.style == "title":
            size = short * 0.085 * self.scale
        else:
            size = short * 0.058 * self.scale
        # 長い行は画面幅に収まるよう縮める（全角 1 文字 ≒ フォントサイズ幅）
        longest = max(sum(1.0 if ord(ch) > 0x2E7F else 0.55 for ch in ln) for ln in lines)
        size = max(12, int(min(size, self.w * 0.9 / max(longest, 1))))
        gap = size * 0.35
        block = len(lines) * size + (len(lines) - 1) * gap
        if t.style == "title":
            top = (self.h - block) / 2
        else:
            top = self.h - block - self.h * 0.07
        fd = min(0.3, (t.end - t.start) / 4)
        a, b = t.start, t.end
        alpha = (f"if(lt(t,{a + fd:.3f}),(t-{a:.3f})/{fd:.3f},"
                 f"if(gt(t,{b - fd:.3f}),({b:.3f}-t)/{fd:.3f},1))") if fd > 0 else "1"
        out = []
        for i, ln in enumerate(lines):
            y = top + i * (size + gap)
            opts = [
                f"fontfile={self.font}", f"textfile={self._textfile(ln)}", "expansion=none",
                f"fontsize={size}", "fontcolor=white",
                f"borderw={max(2, size // 12)}", "bordercolor=black@0.85",
                f"shadowx={max(1, size // 20)}", f"shadowy={max(1, size // 20)}", "shadowcolor=black@0.5",
                "x=(w-text_w)/2", f"y={y:.0f}",
                f"enable='between(t,{a:.3f},{b:.3f})'", f"alpha='{alpha}'",
            ]
            if self.box and t.style == "caption":
                opts += ["box=1", "boxcolor=black@0.45", f"boxborderw={max(4, size // 4)}"]
            out.append("drawtext=" + ":".join(opts))
        return out


# --------------------------------------------------------------------------- #
# 書き出し
# --------------------------------------------------------------------------- #
def render(clips: list[Clip], output: str, width: int, height: int, fps: float,
           fade: float, bgm: str | None, bgm_volume: float, mute_original: bool,
           crf: int, preset: str, title: str = "", ending: str = "",
           title_secs: float = 3.5, card: bool = False, font: str | None = None,
           telop_scale: float = 1.0, telop_box: bool = False,
           title_len: float | None = None, ending_len: float | None = None,
           bgm_start: float = 0.0) -> None:
    infos = {c.file: probe(c.file) for c in clips}
    tmpdir = tempfile.mkdtemp(prefix="digest_")
    try:
        need_text = bool(title or ending or any(c.text.strip() for c in clips))
        writer = (TelopWriter(tmpdir, find_font(font), width, height, telop_scale, telop_box)
                  if need_text else None)
        enc = ["-c:v", "libx264", "-preset", preset, "-crf", str(crf),
               "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]

        title_len = title_secs if title_len is None else title_len
        ending_len = title_secs if ending_len is None else ending_len

        def card_part(name: str, text: str, d: float) -> str:
            """黒い背景に文字だけのタイトル／エンディング画面"""
            fd = min(fade if fade > 0 else 0.5, d / 3)
            vf = ",".join(writer.filters(Telop(text, "title", 0.0, d)) +
                          [f"fade=t=in:st=0:d={fd:.3f}", f"fade=t=out:st={d - fd:.3f}:d={fd:.3f}"])
            path = os.path.join(tmpdir, name)
            run(["ffmpeg", "-y", "-v", "error",
                 "-f", "lavfi", "-i", f"color=c=black:s={width}x{height}:r={fps:.3f}:d={d:.3f}",
                 "-f", "lavfi", "-t", f"{d:.3f}", "-i", "anullsrc=r=48000:cl=stereo",
                 "-map", "0:v", "-map", "1:a", "-vf", vf + ",format=yuv420p", *enc,
                 "-frames:v", str(max(1, round(d * fps))), "-t", f"{d:.3f}", path], cwd=tmpdir)
            return path

        parts = []
        card_total = 0.0
        if title and card and title_len > 0:
            parts.append(card_part("part_0000_title.mp4", title, title_len))
            card_total += title_len

        vf_base = (f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                   f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,fps={fps:.3f},"
                   "format=yuv420p")
        for k, c in enumerate(clips, 1):
            d = c.duration
            fd = min(fade, d / 3)
            filters = [vf_base]
            telops = []
            if title and not card and k == 1:
                telops.append(Telop(title, "title", fd, min(d - fd, fd + title_secs)))
            if ending and not card and k == len(clips):
                telops.append(Telop(ending, "title", max(fd, d - fd - title_secs), d - fd))
            if c.text.strip():
                cap_end = d - fd
                telops.append(Telop(c.text, "caption", fd, cap_end))
            for t in telops:
                if t.end - t.start > 0.2:
                    filters += writer.filters(t)
            af = "aresample=48000,aformat=channel_layouts=stereo"
            if fd > 0:
                filters += [f"fade=t=in:st=0:d={fd:.3f}", f"fade=t=out:st={d - fd:.3f}:d={fd:.3f}"]
                af += f",afade=t=in:st=0:d={fd:.3f},afade=t=out:st={d - fd:.3f}:d={fd:.3f}"
            part = os.path.join(tmpdir, f"part_{k:04d}.mp4")
            src = os.path.abspath(c.file)
            cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{c.start:.3f}", "-t", f"{d:.3f}", "-i", src]
            if infos[c.file].has_audio:
                cmd += ["-map", "0:v:0", "-map", "0:a:0"]
            else:
                cmd += ["-f", "lavfi", "-t", f"{d:.3f}", "-i", "anullsrc=r=48000:cl=stereo",
                        "-map", "0:v:0", "-map", "1:a:0"]
            cmd += ["-vf", ",".join(filters), "-af", af, *enc,
                    "-frames:v", str(max(1, round(d * fps))), "-t", f"{d:.3f}", part]
            print(f"\r  切り出し中 {k}/{len(clips)}", end="", file=sys.stderr, flush=True)
            run(cmd, cwd=tmpdir)
            parts.append(part)
        log("")
        if ending and card and ending_len > 0:
            parts.append(card_part("part_9999_ending.mp4", ending, ending_len))
            card_total += ending_len

        list_file = os.path.join(tmpdir, "list.txt")
        with open(list_file, "w", encoding="utf-8") as f:
            for p in parts:
                f.write(f"file '{p}'\n")

        if not bgm:
            log("  つなぎ合わせ中...")
            run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", list_file,
                 "-c", "copy", "-movflags", "+faststart", output])
            return

        joined = os.path.join(tmpdir, "joined.mp4")
        run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", list_file,
             "-c", "copy", joined])
        total = sum(round(c.duration * fps) / fps for c in clips) + card_total
        out_fade = min(3.0, total / 4)
        log("  BGM を合成中...")
        # つないだ映像は数十ミリ秒遅れて始まることがあるので、BGM もその分遅らせて拍とカットを揃える
        res = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=start_time", "-of", "csv=p=0", joined], capture_output=True, text=True)
        try:
            v_delay = max(0.0, float(res.stdout.strip().strip(",")))
        except ValueError:
            v_delay = 0.0
        bgm_chain = (f"[1:a]aresample=48000,aformat=channel_layouts=stereo,volume={bgm_volume},"
                     f"atrim=0:{total:.3f},afade=t=in:st=0:d=1,"
                     f"afade=t=out:st={total - out_fade:.3f}:d={out_fade:.3f},"
                     f"adelay={int(round(v_delay * 1000))}:all=1[b]")
        if mute_original:
            fc = bgm_chain.replace("[b]", "[mix]")
        else:
            fc = bgm_chain + ";[0:a][b]amix=inputs=2:duration=first:normalize=0[mix]"
        run(["ffmpeg", "-y", "-v", "error", "-i", joined,
             "-stream_loop", "-1", "-ss", f"{bgm_start:.3f}", "-i", bgm,
             "-filter_complex", fc, "-map", "0:v", "-map", "[mix]",
             "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", f"{total:.3f}",
             "-movflags", "+faststart", output])
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# --------------------------------------------------------------------------- #
# 場面リストの保存・読み込み
# --------------------------------------------------------------------------- #
def save_list(clips: list[Clip], path: str) -> None:
    data = {
        "説明": "start / end は秒。text に文字を入れるとそのカットの画面下にテロップが出ます（改行は \\n）。"
                "行を消したり数字を直したりしてから --list で読み込むと、その通りに書き出します。",
        "clips": [asdict(c) | {"start_hms": fmt_time(c.start), "end_hms": fmt_time(c.end)} for c in clips],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_list(path: str) -> list[Clip]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    base = Path(path).resolve().parent
    clips = []
    for c in data["clips"]:
        file = c["file"]
        if not os.path.isabs(file) and not os.path.exists(file):
            file = str(base / file)
        if not os.path.exists(file):
            sys.exit(f"エラー: リストにある素材 {c['file']} が見つかりません")
        start, end = float(c["start"]), float(c["end"])
        if end <= start:
            sys.exit(f"エラー: {c['file']} の start({start}) が end({end}) 以上です")
        peak = c.get("peak")
        clips.append(Clip(file, start, end, float(c.get("score", 0)), str(c.get("text", "") or ""),
                          float(peak) if peak is not None else None))
    return clips


def print_clips(clips: list[Clip]) -> None:
    log(f"\n選ばれた場面 ({len(clips)} カット, 合計 {fmt_time(sum(c.duration for c in clips))})")
    for k, c in enumerate(clips, 1):
        log(f"  {k:2d}. {Path(c.file).name}  {fmt_time(c.start)} 〜 {fmt_time(c.end)}"
            f"  ({c.duration:.1f}秒, スコア {c.score:+.2f})" + (f"  「{c.text}」" if c.text else ""))


# --------------------------------------------------------------------------- #
# メイン
# --------------------------------------------------------------------------- #
def parse_size(s: str) -> tuple[int, int]:
    try:
        w, h = s.lower().split("x")
        return int(w) // 2 * 2, int(h) // 2 * 2
    except ValueError:
        raise argparse.ArgumentTypeError("サイズは 1920x1080 のように指定してください")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="動画から盛り上がった場面を自動で切り出してダイジェスト動画を作ります。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="使い方の例:" + __doc__.split("使い方の例:")[1].split("必要なもの")[0],
    )
    p.add_argument("inputs", nargs="*", help="素材の動画ファイル（複数可。指定した順につなぎます）")
    p.add_argument("-o", "--output", help="出力ファイル名（既定: 最初の素材名_digest.mp4）")
    p.add_argument("-l", "--length", type=float, default=60, help="ダイジェストの長さ（秒, 既定 60）")
    p.add_argument("-c", "--clip", type=float, default=6, help="1 カットの長さ（秒, 既定 6）")
    p.add_argument("--gap", type=float, default=4, help="カット同士の最低間隔（秒, 既定 4）")
    p.add_argument("--skip-head", type=float, default=0, help="各素材の冒頭を何秒使わないか")
    p.add_argument("--skip-tail", type=float, default=0, help="各素材の末尾を何秒使わないか")
    p.add_argument("--fade", type=float, help="カットのつなぎのフェード（秒, 0 で無し。既定 0.4, --beat-sync では 0）")
    p.add_argument("--bgm", help="BGM にする音楽ファイル（ループします）")
    p.add_argument("--bgm-volume", type=float, default=0.35, help="BGM の音量（既定 0.35）")
    p.add_argument("--mute", action="store_true", help="元の音声を消して BGM だけにする")
    p.add_argument("--beat-sync", action="store_true",
                   help="BGM のリズムに合わせてカットを切り替える（--bgm が必要）")
    p.add_argument("--beats", type=int, default=4,
                   help="--beat-sync で 1 カットを何拍にするか（既定 4 = 1 小節。2 でよりテンポよく）")
    p.add_argument("--bgm-start", type=float, help="BGM を曲の何秒目から流すか（既定: 最初の小節の頭）")
    p.add_argument("--title", default="", help="冒頭に出すタイトル（\\n で改行）")
    p.add_argument("--ending", default="", help="最後に出す文字（例: ご参加ありがとうございました）")
    p.add_argument("--title-secs", type=float, default=3.5, help="タイトル／エンディングの表示秒数（既定 3.5）")
    p.add_argument("--card", action="store_true", help="タイトル／エンディングを映像に重ねず、黒背景の画面にする")
    p.add_argument("--captions", nargs="+", metavar="文字",
                   help="各カットの画面下テロップを順番に指定（\"\" で飛ばす）")
    p.add_argument("--telop-size", type=float, default=1.0, help="テロップの大きさの倍率（既定 1.0）")
    p.add_argument("--telop-box", action="store_true", help="画面下テロップに半透明の黒帯を敷く")
    p.add_argument("--font", help="テロップのフォントファイル（既定: 自動で日本語フォントを探す）")
    p.add_argument("--size", type=parse_size, help="出力サイズ（例 1920x1080。既定: 最初の素材と同じ）")
    p.add_argument("--fps", type=float, help="出力フレームレート（既定: 最初の素材と同じ）")
    p.add_argument("--quality", type=int, default=20, help="画質 CRF（小さいほど高画質, 既定 20）")
    p.add_argument("--preset", default="veryfast", help="x264 プリセット（既定 veryfast）")
    p.add_argument("--w-audio", type=float, default=0.6, help="音の盛り上がりの重み（既定 0.6）")
    p.add_argument("--w-motion", type=float, default=0.3, help="映像の動きの重み（既定 0.3）")
    p.add_argument("--w-scene", type=float, default=0.1, help="場面転換の重み（既定 0.1）")
    p.add_argument("--save-list", metavar="JSON", help="選んだ場面リストを JSON に保存")
    p.add_argument("--list", metavar="JSON", help="場面リスト JSON から書き出す（解析を省略）")
    p.add_argument("--analyze-only", action="store_true", help="解析と場面選びだけ行い、動画は作らない")
    args = p.parse_args(argv)

    require_ffmpeg()
    if args.beat_sync and not args.bgm:
        p.error("--beat-sync には --bgm で曲を指定してください")
    if args.bgm and not os.path.exists(args.bgm):
        sys.exit(f"エラー: BGM {args.bgm} が見つかりません")
    if args.beats < 1:
        p.error("--beats は 1 以上にしてください")
    if args.fade is None:
        args.fade = 0.0 if args.beat_sync else 0.4

    first_file = args.inputs[0] if args.inputs else None
    if args.list:
        clips = load_list(args.list)
        first_file = clips[0].file if clips else None
    if first_file is None:
        p.error("素材の動画ファイルを指定してください（または --list）")
    first = probe(first_file)
    width, height = args.size or (first.width // 2 * 2, first.height // 2 * 2)
    fps = args.fps or min(first.fps, 60.0)

    plan = None
    if args.beat_sync:
        beats = detect_beats(args.bgm)
        log(f"BGM のテンポ: 約 {beats.bpm:.0f} BPM（1 カット = {args.beats} 拍 = "
            f"{args.beats * 60 / beats.bpm:.2f} 秒）")
        plan = plan_beats(beats, fps, args.beats, args.length, bool(args.title) and args.card,
                          bool(args.ending) and args.card, args.title_secs, args.bgm_start)
        if not plan.cut_lens:
            sys.exit("エラー: 曲が短すぎてカットを作れません")
        song_left = beats.song_len - plan.bgm_start
        if args.length > song_left:
            log(f"注意: 曲の残りが {song_left:.0f} 秒なので、それに収まる長さにします")

    if args.list:
        pass
    else:
        if not args.inputs:
            p.error("素材の動画ファイルを指定してください（または --list）")
        for f in args.inputs:
            if not os.path.exists(f):
                sys.exit(f"エラー: {f} が見つかりません")
        infos = [probe(f) for f in args.inputs]
        total_src = sum(i.duration for i in infos)
        log(f"素材 {len(infos)} 本, 合計 {fmt_time(total_src)}")
        target = min(args.length, total_src)
        clip_len = args.clip
        if plan is not None:
            clip_len = float(np.median(plan.cut_lens))
            target = min(sum(plan.cut_lens), total_src)
        if clip_len <= 0 or target <= 0:
            sys.exit("エラー: 長さの指定が正しくありません")
        analyses = [analyze(i, args.w_audio, args.w_motion, args.w_scene) for i in infos]
        clips = select_clips(analyses, target, clip_len, args.gap, args.skip_head, args.skip_tail)
        if not clips:
            sys.exit("エラー: 場面を選べませんでした（--skip-head / --skip-tail が長すぎませんか？）")

    if plan is not None:
        if len(clips) < len(plan.cut_lens):
            plan.cut_lens = plan.cut_lens[:len(clips)]
        clips = fit_to_lengths(clips, plan.cut_lens)

    if args.captions:
        if len(args.captions) > len(clips):
            log(f"注意: テロップが {len(args.captions)} 個ありますが、カットは {len(clips)} 個です。余りは使いません")
        for c, t in zip(clips, args.captions):
            c.text = t
    print_clips(clips)
    if args.save_list:
        save_list(clips, args.save_list)
        log(f"\n場面リストを保存しました: {args.save_list}")
    if args.analyze_only:
        return

    output = args.output or str(Path(clips[0].file).with_name(Path(clips[0].file).stem + "_digest.mp4"))
    if os.path.abspath(output) in {os.path.abspath(c.file) for c in clips}:
        sys.exit("エラー: 出力ファイル名が素材と同じです")

    log(f"\n書き出し: {output} ({width}x{height}, {fps:.2f}fps)")
    render(clips, output, width, height, fps, args.fade, args.bgm, args.bgm_volume,
           args.mute, args.quality, args.preset, title=args.title, ending=args.ending,
           title_secs=args.title_secs, card=args.card, font=args.font,
           telop_scale=args.telop_size, telop_box=args.telop_box,
           title_len=plan.title_len if plan else None, ending_len=plan.ending_len if plan else None,
           bgm_start=plan.bgm_start if plan else (args.bgm_start or 0.0))
    log(f"\n完成しました: {output}")


if __name__ == "__main__":
    main()
