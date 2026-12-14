"""Run ``long_audio_diff`` on two tracks of the open Audacity project.

Audacity cannot run this algorithm in-app (Nyquist has no numpy/librosa), so
this script drives a running Audacity through its ``mod-script-pipe`` module:
it exports two tracks, diffs them, and writes the edits back as two label
tracks: audio REMOVED from track 1 and audio ADDED in track 2, each on its
own file's timeline.

Setup: Audacity > Preferences > Modules > mod-script-pipe = Enabled, restart.

Usage:
    python audacity_diff.py [--track1 0 --track2 1] [--window 20]

Track numbers are positions in the project (0 = first track of any kind).
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from long_audio_diff import diff_long_audio


class AudacityError(RuntimeError):
    """Raised when Audacity reports that a scripting command failed."""


class AudacityPipe:
    """Minimal client for Audacity's ``mod-script-pipe``."""

    def __init__(self, to_file, from_file):
        """Wrap already opened command (write) and reply (read) streams."""
        self._to = to_file
        self._from = from_file

    @classmethod
    def connect(cls):
        """Open the platform's Audacity pipes (Audacity must be running)."""
        if sys.platform == 'win32':
            to_name, from_name = r'\\.\pipe\ToSrvPipe', r'\\.\pipe\FromSrvPipe'
        else:
            uid = os.getuid()
            to_name = f'/tmp/audacity_script_pipe.to.{uid}'
            from_name = f'/tmp/audacity_script_pipe.from.{uid}'
        if not os.path.exists(to_name):
            raise AudacityError(
                'Audacity pipe not found. Start Audacity and enable '
                'Preferences > Modules > mod-script-pipe, then restart it.')
        return cls(open(to_name, 'w', encoding='utf-8'),
                   open(from_name, 'rt', encoding='utf-8'))

    def send(self, command):
        """Send one command and return Audacity's reply text.

        Raises:
            AudacityError: if the batch command did not finish with OK.
        """
        self._to.write(command + '\n')
        self._to.flush()
        lines = []
        while True:
            line = self._from.readline()
            if line == '':
                raise AudacityError('Audacity closed the pipe.')
            if line == '\n' and lines:
                break
            lines.append(line)
        reply = ''.join(lines).strip()
        if 'BatchCommand finished: OK' not in reply:
            raise AudacityError(f'{command!r} failed: {reply}')
        return reply


def list_tracks(pipe):
    """Return the project's tracks as a list of dicts (index = position)."""
    tracks = _parse_json_reply(pipe.send('GetInfo: Type=Tracks Format=JSON'))
    for i, track in enumerate(tracks):
        track['index'] = i
    return tracks


def pick_tracks(tracks, track1=None, track2=None):
    """Choose the two audio tracks to compare.

    Args:
        tracks: Output of ``list_tracks``.
        track1: Project position of the original track (default: first audio).
        track2: Project position of the modified track (default: second).

    Returns:
        Tuple of two track dicts.
    """
    audio = [t for t in tracks if t.get('kind') == 'wave']
    by_index = {t['index']: t for t in audio}
    if track1 is None or track2 is None:
        if len(audio) < 2:
            raise AudacityError('Need at least two audio tracks in the project.')
        track1 = audio[0]['index'] if track1 is None else track1
        track2 = audio[1]['index'] if track2 is None else track2
    for n in (track1, track2):
        if n not in by_index:
            raise AudacityError(f'Track {n} is not an audio track.')
    return by_index[track1], by_index[track2]


def export_track(pipe, track, path):
    """Export one track as a mono WAV file."""
    pipe.send(f'Select: Start=0 End={track["end"]} Track={track["index"]} '
              'TrackCount=1 Mode=Set')
    pipe.send(f'Export2: Filename="{path}" NumChannels=1')


def build_labels(result, show_same=False, min_span_s=5.0):
    """Turn a ``diff_long_audio`` result into label groups, one per file.

    Each edit is a span on the timeline of the file it belongs to, so it sits
    exactly over the audio that was removed or added.

    Args:
        result: Output of ``diff_long_audio``.
        show_same: Also label the stretches common to both files.
        min_span_s: Hide removed/added spans shorter than this; they are
            mostly boundary slack, not edits.

    Returns:
        Dict mapping a label-track name to a sorted list of
        ``(start, end, text)``.
    """
    removed = [(a, b, f'REMOVED {b - a:.1f}s') for a, b in result['unique_1']
               if b - a >= min_span_s]
    added = [(a, b, f'ADDED {b - a:.1f}s') for a, b in result['unique_2']
             if b - a >= min_span_s]
    if show_same:
        removed += [(s.t1_start, s.t1_end, f'same (offset {s.offset:+.1f}s)')
                    for s in result['common']]
    return {'REMOVED from track 1': sorted(removed),
            'ADDED in track 2': sorted(added)}


def _parse_json_reply(reply):
    """Extract the JSON document from a ``GetInfo`` reply."""
    return json.loads(reply[reply.index('['):reply.rindex(']') + 1])


def _blank_label_index(pipe):
    """Return the index of the new label: the blank one in the last label track.

    Audacity keeps labels sorted by start time, so the index of a freshly
    added label depends on the labels around it and cannot be counted.
    Earlier label tracks are skipped (but counted in the index).
    """
    tracks = _parse_json_reply(pipe.send('GetInfo: Type=Labels Format=JSON'))
    before = sum(len(labels) for _, labels in tracks[:-1])
    for i, (_, _, text) in enumerate(tracks[-1][1]):
        if text == '':
            return before + i
    raise AudacityError('Could not find the label that was just added.')


def write_labels(pipe, groups):
    """Create one named label track per group and add its labels."""
    n_tracks = len(list_tracks(pipe))
    for name, labels in groups.items():
        pipe.send('NewLabelTrack:')
        pipe.send(f'SetTrack: Track={n_tracks} Name="{name}"')
        n_tracks += 1
        for start, end, text in labels:
            pipe.send(f'Select: Start={start:.3f} End={end:.3f} Mode=Set')
            pipe.send('AddLabel:')
            pipe.send(f'SetLabel: Label={_blank_label_index(pipe)} '
                      f'Text="{text}"')


def run(pipe, track1=None, track2=None, window_s=20.0, diff_fn=diff_long_audio,
        show_same=False, min_span_s=5.0):
    """Export two tracks, diff them and write labels back into Audacity.

    Args:
        pipe: Object with ``send(command) -> reply``.
        track1, track2: Project positions of the tracks (default: first two
            audio tracks).
        window_s: LCS refinement half-window in seconds.
        diff_fn: Diff function; replaced in tests.
        show_same: Also label common stretches.
        min_span_s: Hide removed/added spans shorter than this.

    Returns:
        The label groups that were written.
    """
    t1, t2 = pick_tracks(list_tracks(pipe), track1, track2)
    with tempfile.TemporaryDirectory() as tmp:
        p1, p2 = Path(tmp) / 'track1.wav', Path(tmp) / 'track2.wav'
        export_track(pipe, t1, p1)
        export_track(pipe, t2, p2)
        result = diff_fn(p1, p2, refine_window_s=window_s)
    groups = build_labels(result, show_same, min_span_s)
    write_labels(pipe, groups)
    return groups


def main():
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--track1', type=int, help='original track position')
    parser.add_argument('--track2', type=int, help='modified track position')
    parser.add_argument('--window', type=float, default=20.0,
                        help='LCS refinement half-window in seconds')
    parser.add_argument('--show-same', action='store_true',
                        help='also label stretches common to both tracks')
    parser.add_argument('--min-span', type=float, default=5.0,
                        help='hide removed/added spans shorter than this (s)')
    args = parser.parse_args()
    groups = run(AudacityPipe.connect(), args.track1, args.track2,
                 args.window, show_same=args.show_same,
                 min_span_s=args.min_span)
    for name, labels in groups.items():
        print(name)
        for start, end, text in labels:
            print(f'  {start:9.2f}-{end:9.2f}s  {text}')


if __name__ == '__main__':
    main()
