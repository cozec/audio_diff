"""Plot how ``long_audio_diff`` works on two recordings.

Three panels:
1. Equal fingerprint hashes as (time, offset) points. Common audio forms
   horizontal lines; chance matches scatter.
2. Histogram of offsets: one peak per constant-offset segment.
3. The LCS refinement window around one boundary: matches stop at the cut.

Usage:
    python plot_long_algo.py original.wav edited.mp3 out.png \
        [--segment 1] [--edge end] [--true-cut 1000]
"""
import argparse
import tempfile
from pathlib import Path

import librosa
import matplotlib
import numpy as np
import soundfile as sf

from compare_audio_mel import MelSpectrogramComparator
from long_audio_diff import (FPS, SR, find_common_segments, find_peaks,
                             make_hashes, match_hashes, merge_same_offset,
                             refine_edge)

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

BIN_FRAMES = 8  # same offset bin width as long_audio_diff.offset_runs
MIN_VOTES = 100


def window_matches(y1, y2, t1, offset, window_s):
    """Run the LCS comparison in a window and return its matched pairs.

    Returns:
        Tuple ``(times1, deviation, a1, b1)``: file-1 time of each matched
        frame pair, its deviation from ``offset`` (seconds), and the window
        limits in file 1.
    """
    a1, b1 = max(0.0, t1 - window_s), min(len(y1) / SR, t1 + window_s)
    a2 = max(0.0, t1 + offset - window_s)
    b2 = min(len(y2) / SR, t1 + offset + window_s)
    with tempfile.TemporaryDirectory() as tmp:
        p1, p2 = Path(tmp) / 'w1.wav', Path(tmp) / 'w2.wav'
        sf.write(p1, y1[int(a1 * SR):int(b1 * SR)], SR)
        sf.write(p2, y2[int(a2 * SR):int(b2 * SR)], SR)
        comp = MelSpectrogramComparator(p1, p2)
        mel1 = comp.load_and_convert_to_mel(comp.file1_path)
        mel2 = comp.load_and_convert_to_mel(comp.file2_path)
        _, directions, _ = comp.find_lcs_with_backtrack(mel1, mel2)
        pairs = np.array(comp.backtrack_segments(directions, mel1, mel2))
    times1, times2 = pairs[:, 0] + a1, pairs[:, 1] + a2
    return times1, (times2 - times1) - offset, a1, b1


def plot_long_algo(file1, file2, output_path, segment=0, edge='end',
                   window_s=20.0, true_cut=None):
    """Create the three-panel algorithm figure.

    Args:
        file1: Path of the original audio.
        file2: Path of the modified audio.
        output_path: PNG to write.
        segment: Index of the common segment whose boundary panel 3 shows.
        edge: ``'start'`` or ``'end'`` boundary of that segment.
        window_s: LCS refinement half-window in seconds.
        true_cut: Optional known cut time (file 1, seconds) to mark.
    """
    y1, _ = librosa.load(file1, sr=SR, mono=True)
    y2, _ = librosa.load(file2, sr=SR, mono=True)
    f1, b1 = find_peaks(y1)
    f2, b2 = find_peaks(y2)
    h1, t1 = make_hashes(f1, b1)
    h2, t2 = make_hashes(f2, b2)
    m1, m2 = match_hashes(h1, t1, h2, t2)
    segs = merge_same_offset(find_common_segments(y1, y2, MIN_VOTES))
    offsets_s = (m2 - m1) / FPS

    fig, ax = plt.subplots(1, 3, figsize=(21, 5.5))

    # 1. fingerprint votes
    rng = np.random.default_rng(0)
    pick = rng.choice(len(m1), min(len(m1), 150000), replace=False)
    ax[0].scatter(m1[pick] / FPS / 60, offsets_s[pick], s=2, alpha=0.25,
                  color='tab:blue', rasterized=True)
    seg_offsets = [s.offset for s in segs]
    pad = max(20.0, 0.5 * (max(seg_offsets) - min(seg_offsets)))
    ax[0].set(ylim=(min(seg_offsets) - pad, max(seg_offsets) + pad),
              xlabel='Time - Original (min)',
              ylabel='Offset of matching hash: t2 - t1 (s)',
              title=f'1. Fingerprint matches ({len(m1):,} equal hashes)\n'
                    'constant-offset lines = common audio, '
                    'scatter = chance matches')
    ax[0].grid(alpha=0.3)

    # 2. offset histogram
    bins = np.floor_divide(m2 - m1, BIN_FRAMES)
    base = bins.min()
    smooth = np.convolve(np.bincount(bins - base), np.ones(3), mode='same')
    centers = (np.arange(len(smooth)) + base) * BIN_FRAMES / FPS
    ax[1].semilogy(centers, np.maximum(smooth, 1), color='tab:blue', lw=1)
    ax[1].axhline(MIN_VOTES, color='red', ls='--',
                  label=f'min_votes = {MIN_VOTES}')
    for s in segs:
        k = int(round(s.offset * FPS / BIN_FRAMES - base))
        top = smooth[max(k - 1, 0):k + 2].max()
        ax[1].annotate(f'{s.offset:+.0f}s', (s.offset, max(top, 1)),
                       textcoords='offset points', xytext=(0, 6),
                       ha='center', fontsize=9, color='green')
    ax[1].set(xlim=ax[0].get_ylim(), xlabel='Offset t2 - t1 (s)',
              ylabel='Votes (log)',
              title='2. Offset histogram: one peak per constant-offset '
                    'segment')
    ax[1].legend()
    ax[1].grid(alpha=0.3)

    # 3. refinement window around one boundary
    seg = segs[segment]
    coarse = seg.t1_end if edge == 'end' else seg.t1_start
    times1, dev, a1, b1w = window_matches(y1, y2, coarse, seg.offset,
                                          window_s)
    on = np.abs(dev) <= 0.1
    refined = refine_edge(y1, y2, coarse, seg.offset, edge, window_s)
    ax[2].scatter(times1[~on], dev[~on], s=6, color='lightgray',
                  label='LCS matches off the offset (ignored)')
    ax[2].scatter(times1[on], dev[on], s=8, color='green',
                  label=f'LCS matches within 0.1 s of offset '
                        f'{seg.offset:+.0f}s')
    ax[2].axvline(coarse, color='tab:orange', ls='--', lw=2,
                  label=f'coarse boundary {coarse:.1f}s')
    ax[2].axvline(refined, color='red', lw=2,
                  label=f'refined boundary {refined:.1f}s')
    if true_cut is not None:
        ax[2].axvline(true_cut, color='black', ls=':', lw=2,
                      label=f'true cut {true_cut:.1f}s')
    ax[2].set(xlim=(a1, b1w), ylim=(-30, 30),
              xlabel='Time - Original (s)',
              ylabel='Match deviation from segment offset (s)',
              title=f'3. LCS only in a +/-{window_s:g} s window around the '
                    f'boundary\n{edge} of segment {segment}: matches stop '
                    'at the cut')
    ax[2].legend(loc='upper right', fontsize=8)
    ax[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches='tight')
    plt.close()


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('file1')
    parser.add_argument('file2')
    parser.add_argument('output')
    parser.add_argument('--segment', type=int, default=0,
                        help='index of the common segment for panel 3')
    parser.add_argument('--edge', choices=['start', 'end'], default='end')
    parser.add_argument('--window', type=float, default=20.0)
    parser.add_argument('--true-cut', type=float, default=None,
                        help='known cut time in file 1 (seconds) to mark')
    args = parser.parse_args()
    plot_long_algo(args.file1, args.file2, args.output, args.segment,
                   args.edge, args.window, args.true_cut)


if __name__ == '__main__':
    main()
