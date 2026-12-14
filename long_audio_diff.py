"""Coarse-to-fine audio diff for long recordings (e.g. a 2-hour movie).

The mel-spectrogram + LCS comparison in ``compare_audio_mel`` is O(m * n) in
the number of frames, which is infeasible for hours of audio. This module
avoids the quadratic cost in three steps:

1. **Anchor**: fingerprint both files (spectral peak pairs, Shazam style) and
   vote on the time offset ``t2 - t1`` of equal hashes. A run of votes at one
   offset is a common segment; an offset change marks a cut or an insertion.
2. **Chain**: keep the heaviest monotonic chain of those segments.
3. **Refine**: run the existing mel + LCS comparison only on a small window
   around each segment boundary to pin the cut point to ~10 ms.

Cost is roughly linear in the file length plus a small LCS per boundary.

Usage:
    python long_audio_diff.py <audio_file1> <audio_file2>
"""
import argparse
import tempfile
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter

from compare_audio_mel import MelSpectrogramComparator

SR = 16000
N_FFT = 1024
HOP = 256  # 16 ms -> 62.5 fingerprint frames per second
FPS = SR / HOP
MIN_UNIQUE_S = 1.0  # boundary resolution is ~0.5 s; ignore smaller gaps


@dataclass
class CommonSegment:
    """A stretch of audio present in both files at a constant time offset."""

    t1_start: float
    t1_end: float
    t2_start: float
    t2_end: float
    votes: int = 0

    @property
    def offset(self):
        """Return ``t2 - t1`` in seconds for this segment."""
        return self.t2_start - self.t1_start


def find_peaks(y, chunk_s=30.0, pad_s=2.0, neighborhood=(21, 21),
               floor_db=-30.0):
    """Find spectral peaks of ``y`` chunk by chunk to bound memory.

    Args:
        y: Mono audio at ``SR``.
        chunk_s: Chunk length in seconds.
        pad_s: Extra audio on both sides of a chunk so peak picking at chunk
            edges matches the interior.
        neighborhood: (frequency bins, frames) region a peak must dominate.
        floor_db: Peaks below this level relative to the chunk maximum are
            ignored.

    Returns:
        Tuple ``(frames, bins)`` of int64 arrays sorted by frame.
    """
    chunk = int(chunk_s * SR) // HOP * HOP
    pad = int(pad_s * SR) // HOP * HOP
    all_frames, all_bins = [], []
    for start in range(0, len(y), chunk):
        lo = max(0, start - pad)
        seg = y[lo:start + chunk + pad]
        mag = np.abs(librosa.stft(seg, n_fft=N_FFT, hop_length=HOP))
        if mag.max() < 1e-4:  # digital silence
            continue
        db = librosa.amplitude_to_db(mag, ref=np.max)
        is_peak = (db == maximum_filter(db, size=neighborhood)) & (db > floor_db)
        bins, k = np.nonzero(is_peak)
        frames = lo // HOP + k
        keep = (frames * HOP >= start) & (frames * HOP < start + chunk)
        all_frames.append(frames[keep])
        all_bins.append(bins[keep])
    if not all_frames:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    frames = np.concatenate(all_frames).astype(np.int64)
    bins = np.concatenate(all_bins).astype(np.int64)
    order = np.lexsort((bins, frames))
    return frames[order], bins[order]


def make_hashes(frames, bins, fan_out=5, max_dt=63):
    """Pair each peak with the next ``fan_out`` peaks to form landmark hashes.

    Returns:
        Tuple ``(hashes, anchor_frames)``; hash = (f1, f2, dt) packed in int64.
    """
    hashes, anchors = [], []
    for k in range(1, fan_out + 1):
        if len(frames) <= k:
            break
        dt = frames[k:] - frames[:-k]
        ok = (dt >= 1) & (dt <= max_dt)
        hashes.append((bins[:-k][ok] << 16) | (bins[k:][ok] << 6) | dt[ok])
        anchors.append(frames[:-k][ok])
    if not hashes:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(hashes), np.concatenate(anchors)


def match_hashes(h1, t1, h2, t2, max_occurrence=20):
    """Join two hash sets and return the matching frame pairs ``(t1, t2)``.

    Hashes that occur more than ``max_occurrence`` times in file 1 (e.g.
    steady tones) carry little information and are dropped.
    """
    order = np.argsort(h1, kind='stable')
    h1s, t1s = h1[order], t1[order]
    left = np.searchsorted(h1s, h2, side='left')
    right = np.searchsorted(h1s, h2, side='right')
    count = right - left
    count[count > max_occurrence] = 0
    total = int(count.sum())
    idx2 = np.repeat(np.arange(len(h2)), count)
    first = np.repeat(left, count)
    within = np.arange(total) - np.repeat(np.cumsum(count) - count, count)
    return t1s[first + within], t2[idx2]


def offset_runs(m1, m2, bin_frames=8, min_votes=100, max_gap_s=5.0,
                min_dur_s=2.0):
    """Turn matched frame pairs into candidate constant-offset segments.

    Offsets (``m2 - m1``) are histogrammed; each significant peak is one
    candidate offset. Matches at that offset are split into runs wherever
    file-1 time jumps by more than ``max_gap_s``.

    Returns:
        List of ``CommonSegment`` (seconds), possibly overlapping or
        non-monotonic; ``chain_segments`` resolves that.
    """
    if len(m1) == 0:
        return []
    off = m2 - m1
    bins = np.floor_divide(off, bin_frames)
    base = bins.min()
    hist = np.bincount(bins - base)
    smooth = np.convolve(hist, np.ones(3), mode='same')
    # local maxima of the smoothed histogram above the vote threshold
    peaks = np.nonzero((smooth >= min_votes) &
                       (smooth >= np.roll(smooth, 1)) &
                       (smooth > np.roll(smooth, -1)))[0]
    runs = []
    for p in peaks:
        sel = np.abs(bins - base - p) <= 1
        t1, t2 = m1[sel], m2[sel]
        order = np.argsort(t1)
        t1, t2 = t1[order], t2[order]
        cuts = np.nonzero(np.diff(t1) > max_gap_s * FPS)[0] + 1
        for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(t1)]):
            if b - a < min_votes or (t1[b - 1] - t1[a]) < min_dur_s * FPS:
                continue
            o = float(np.median(t2[a:b] - t1[a:b]))
            runs.append(CommonSegment(t1[a] / FPS, t1[b - 1] / FPS,
                                      (t1[a] + o) / FPS,
                                      (t1[b - 1] + o) / FPS, b - a))
    return runs


def chain_segments(segs, tol_s=1.0):
    """Pick the heaviest chain of segments that is monotonic in both files.

    Overlaps up to ``tol_s`` are allowed and trimmed from the later segment.
    """
    segs = sorted(segs, key=lambda s: s.t1_start)
    n = len(segs)
    best = [s.votes for s in segs]
    prev = [-1] * n
    for j in range(n):
        for i in range(j):
            if (segs[i].t1_end <= segs[j].t1_start + tol_s and
                    segs[i].t2_end <= segs[j].t2_start + tol_s and
                    best[i] + segs[j].votes > best[j]):
                best[j] = best[i] + segs[j].votes
                prev[j] = i
    if n == 0:
        return []
    j = int(np.argmax(best))
    chain = []
    while j != -1:
        chain.append(segs[j])
        j = prev[j]
    chain.reverse()
    out = []
    for s in chain:
        if out:
            shift = max(out[-1].t1_end - s.t1_start,
                        out[-1].t2_end - s.t2_start, 0.0)
            s = CommonSegment(s.t1_start + shift, s.t1_end,
                              s.t2_start + shift, s.t2_end, s.votes)
            if s.t1_end <= s.t1_start:
                continue
        out.append(s)
    return out


def merge_same_offset(segs, tol_s=0.5):
    """Merge neighbours with the same offset: no cut can lie between them.

    Sparse fingerprint votes (quiet passages, re-encoding) can split one
    common stretch into several; equal offsets on both sides prove that the
    gap between them is common audio, not an edit.
    """
    out = []
    for s in segs:
        if out and abs(out[-1].offset - s.offset) <= tol_s:
            p = out[-1]
            out[-1] = CommonSegment(p.t1_start, s.t1_end, p.t2_start, s.t2_end,
                                    p.votes + s.votes)
        else:
            out.append(s)
    return out


def refine_edge(y1, y2, t1, offset, edge, window_s=20.0, tol_s=0.1,
                bin_s=0.5, min_bin_matches=2):
    """Pin one segment boundary with the mel + LCS comparison.

    Args:
        y1, y2: Full audio of both files at ``SR``.
        t1: Approximate boundary time in file 1 (seconds).
        offset: Segment offset ``t2 - t1`` (seconds).
        edge: ``'end'`` (last matching frame) or ``'start'`` (first one).
        window_s: Half-width of the window cut from each file.
        tol_s: Max deviation of a matched pair from ``offset`` to be accepted.
        bin_s: Bin width used to judge where matches are dense.
        min_bin_matches: Matches a bin needs to count as dense.

    Returns:
        Refined boundary time in file 1, or ``t1`` if nothing matched.
    """
    a1, b1 = max(0.0, t1 - window_s), min(len(y1) / SR, t1 + window_s)
    a2 = max(0.0, t1 + offset - window_s)
    b2 = min(len(y2) / SR, t1 + offset + window_s)
    if b1 - a1 < 0.5 or b2 - a2 < 0.5:
        return t1
    with tempfile.TemporaryDirectory() as tmp:
        p1, p2 = Path(tmp) / 'w1.wav', Path(tmp) / 'w2.wav'
        sf.write(p1, y1[int(a1 * SR):int(b1 * SR)], SR)
        sf.write(p2, y2[int(a2 * SR):int(b2 * SR)], SR)
        comp = MelSpectrogramComparator(p1, p2)
        mel1 = comp.load_and_convert_to_mel(comp.file1_path)
        mel2 = comp.load_and_convert_to_mel(comp.file2_path)
        _, directions, _ = comp.find_lcs_with_backtrack(mel1, mel2)
        pairs = np.array(comp.backtrack_segments(directions, mel1, mel2))
    if pairs.size == 0:
        return t1
    times1, times2 = pairs[:, 0] + a1, pairs[:, 1] + a2
    ok = np.abs((times2 - times1) - offset) <= tol_s
    if not ok.any():
        return t1
    # Keep the longest run of "dense" bins: isolated chance matches next to
    # the cut (quiet, near-silent frames) must not move the boundary.
    times1 = np.sort(times1[ok])
    idx = np.floor((times1 - a1) / bin_s).astype(int)
    counts = np.bincount(idx, minlength=int((b1 - a1) / bin_s) + 1)
    dense = np.r_[False, counts >= min_bin_matches, False]
    edges = np.diff(dense.astype(int))
    starts, stops = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]
    if len(starts) == 0:
        return t1
    k = int(np.argmax(stops - starts))
    in_run = (idx >= starts[k]) & (idx < stops[k])
    run = times1[in_run]
    return float(run.max() if edge == 'end' else run.min())


def refine_segments(y1, y2, segs, window_s=20.0):
    """Refine every boundary of ``segs`` and keep the chain monotonic."""
    out = []
    for s in segs:
        o = s.offset
        e1 = refine_edge(y1, y2, s.t1_end, o, 'end', window_s)
        s1 = refine_edge(y1, y2, s.t1_start, o, 'start', window_s)
        if out:
            s1 = max(s1, out[-1].t1_end, out[-1].t2_end - o)
        if e1 > s1:
            out.append(CommonSegment(s1, e1, s1 + o, e1 + o, s.votes))
    return out


def find_common_segments(y1, y2, min_votes=100):
    """Anchor + chain: coarse common segments of two long recordings."""
    f1, b1 = find_peaks(y1)
    f2, b2 = find_peaks(y2)
    h1, t1 = make_hashes(f1, b1)
    h2, t2 = make_hashes(f2, b2)
    m1, m2 = match_hashes(h1, t1, h2, t2)
    return chain_segments(offset_runs(m1, m2, min_votes=min_votes))


def diff_long_audio(file1, file2, refine_window_s=20.0, min_votes=100,
                    refine=True):
    """Diff two long recordings.

    Args:
        file1: Path of the original audio.
        file2: Path of the modified audio.
        refine_window_s: Half-width of the LCS refinement window per boundary.
        min_votes: Fingerprint votes required to accept a segment.
        refine: Run the LCS boundary refinement.

    Returns:
        Dict with ``common`` (list of ``CommonSegment``), ``unique_1`` and
        ``unique_2`` (lists of ``(start, end)`` seconds present in only one
        file).
    """
    y1, _ = librosa.load(file1, sr=SR, mono=True)
    y2, _ = librosa.load(file2, sr=SR, mono=True)
    d1, d2 = len(y1) / SR, len(y2) / SR
    segs = merge_same_offset(find_common_segments(y1, y2, min_votes))
    if refine:
        segs = refine_segments(y1, y2, segs, refine_window_s)
    unique_1, unique_2 = [], []
    p1 = p2 = 0.0
    for s in segs + [CommonSegment(d1, d1, d2, d2)]:
        if s.t1_start - p1 > MIN_UNIQUE_S:
            unique_1.append((p1, s.t1_start))
        if s.t2_start - p2 > MIN_UNIQUE_S:
            unique_2.append((p2, s.t2_start))
        p1, p2 = s.t1_end, s.t2_end
    return {'common': segs, 'unique_1': unique_1, 'unique_2': unique_2,
            'durations': (d1, d2)}


def plot_long_diff(res, output_path='long_audio_diff.png'):
    """Plot the segment map and the offset steps of a ``diff_long_audio`` result.

    Left: original time vs modified time; green lines are common segments and
    red bars on the axes mark audio present in only one file. Right: the
    offset ``t2 - t1`` of each common segment; every step is a cut or an
    insertion.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    d1, d2 = res['durations']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6),
                                   gridspec_kw={'width_ratios': [1, 1.3]})
    for s in res['common']:
        ax1.plot([s.t1_start / 60, s.t1_end / 60],
                 [s.t2_start / 60, s.t2_end / 60], color='green', lw=3)
        ax2.plot([s.t1_start / 60, s.t1_end / 60], [s.offset, s.offset],
                 color='green', lw=3)
    for a, b in res['unique_1']:
        ax1.axvspan(a / 60, b / 60, ymin=0, ymax=0.02, color='red')
        ax2.axvspan(a / 60, b / 60, color='red', alpha=0.25)
    for a, b in res['unique_2']:
        ax1.axhspan(a / 60, b / 60, xmin=0, xmax=0.02, color='red')
    ax1.plot([], [], color='green', lw=3, label='Common segment')
    ax1.plot([], [], color='red', lw=6, label='Only in one file')
    ax1.set(xlim=(0, d1 / 60), ylim=(0, d2 / 60),
            xlabel='Time - Original (min)', ylabel='Time - Modified (min)',
            title='Segment map')
    ax1.legend(loc='lower right')
    ax1.grid(alpha=0.3)
    ax2.set(xlim=(0, d1 / 60), xlabel='Time - Original (min)',
            ylabel='Offset: modified - original (s)',
            title='Offset steps (red = removed from original)')
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=130, bbox_inches='tight')
    plt.close()


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('file1')
    parser.add_argument('file2')
    parser.add_argument('--window', type=float, default=20.0,
                        help='LCS refinement half-window in seconds')
    parser.add_argument('--no-refine', action='store_true')
    parser.add_argument('--plot', metavar='PNG', help='save a segment map')
    args = parser.parse_args()
    res = diff_long_audio(args.file1, args.file2, args.window,
                          refine=not args.no_refine)
    if args.plot:
        plot_long_diff(res, args.plot)
    print('Common segments (file1 -> file2):')
    for s in res['common']:
        print(f'  {s.t1_start:9.2f}-{s.t1_end:9.2f}s -> '
              f'{s.t2_start:9.2f}-{s.t2_end:9.2f}s  (offset {s.offset:+.2f}s)')
    print('Only in file1:')
    for a, b in res['unique_1']:
        print(f'  {a:9.2f}-{b:9.2f}s')
    print('Only in file2:')
    for a, b in res['unique_2']:
        print(f'  {a:9.2f}-{b:9.2f}s')


if __name__ == '__main__':
    main()
