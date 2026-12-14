"""Tests for ``audacity_diff`` using a fake Audacity pipe."""
import json

import pytest

from audio_diff.audacity_diff import (AudacityError, AudacityPipe, build_labels,
                           pick_tracks, run)
from audio_diff.long_audio_diff import CommonSegment

TRACKS = [
    {'name': 'orig', 'kind': 'wave', 'end': 100.0},
    {'name': 'notes', 'kind': 'label', 'end': 0.0},
    {'name': 'mod', 'kind': 'wave', 'end': 90.0},
]
RESULT = {
    'common': [CommonSegment(0, 40, 0, 40), CommonSegment(50, 100, 45, 95)],
    'unique_1': [(40, 50)],
    'unique_2': [(40, 45)],
    'durations': (100.0, 95.0),
}


class FakePipe:
    """Fake Audacity: answers GetInfo and keeps labels sorted by start.

    A new label goes before existing labels with the same start, like the
    real thing, which is what made counting label indices wrong.
    """

    def __init__(self):
        self.commands = []
        self.label_tracks = []  # list of lists of [start, end, text]
        self.names = []
        self.selection = (0.0, 0.0)

    def send(self, command):
        self.commands.append(command)
        if command.startswith('GetInfo: Type=Tracks'):
            return json.dumps(TRACKS) + '\nBatchCommand finished: OK'
        if command.startswith('GetInfo: Type=Labels'):
            data = [[3 + i, lt] for i, lt in enumerate(self.label_tracks)]
            return json.dumps(data) + '\nBatchCommand finished: OK'
        if command == 'NewLabelTrack:':
            self.label_tracks.append([])
        if command.startswith('SetTrack'):
            self.names.append(command.split('Name=')[1].strip('"'))
        if command.startswith('Select: Start') and 'Track=' not in command:
            start, end = command.split()[1:3]
            self.selection = (float(start[6:]), float(end[4:]))
        if command == 'AddLabel:':
            labels = self.label_tracks[-1]
            pos = sum(1 for lab in labels if lab[0] < self.selection[0])
            labels.insert(pos, [*self.selection, ''])
        if command.startswith('SetLabel'):
            n = int(command.split()[1][6:])
            flat = [lab for lt in self.label_tracks for lab in lt]
            flat[n][2] = command.split('Text=')[1].strip('"')
        return 'BatchCommand finished: OK'


def test_pick_tracks_defaults_to_first_two_audio_tracks():
    tracks = [dict(t, index=i) for i, t in enumerate(TRACKS)]
    a, b = pick_tracks(tracks)
    assert (a['index'], b['index']) == (0, 2)


def test_pick_tracks_rejects_label_track():
    tracks = [dict(t, index=i) for i, t in enumerate(TRACKS)]
    with pytest.raises(AudacityError):
        pick_tracks(tracks, 0, 1)


def test_build_labels_replaced_when_both_sides_long():
    groups = build_labels(RESULT)
    text = 'REPLACED 10.0s -> 5.0s'
    assert groups['REMOVED from track 1'] == [(40, 50, text)]
    assert groups['ADDED in track 2'] == [(40, 45, text)]
    with_same = build_labels(RESULT, show_same=True)['REMOVED from track 1']
    assert len(with_same) == 3 and with_same == sorted(with_same)


def test_build_labels_removed_added_and_short_spans():
    cut = dict(RESULT, common=[CommonSegment(0, 40, 0, 40),
                               CommonSegment(50, 100, 40, 90)],
               durations=(100.0, 90.0))
    assert build_labels(cut) == {
        'REMOVED from track 1': [(40, 50, 'REMOVED 10.0s')],
        'ADDED in track 2': []}
    ins = dict(RESULT, common=[CommonSegment(0, 40, 0, 40),
                               CommonSegment(40, 100, 50, 110)],
               durations=(100.0, 110.0))
    assert build_labels(ins)['ADDED in track 2'] == [(40, 50, 'ADDED 10.0s')]
    slack = dict(RESULT, common=[CommonSegment(0, 40, 0, 40),
                                 CommonSegment(42, 100, 60, 118)],
                 durations=(100.0, 118.0))
    assert build_labels(slack)['REMOVED from track 1'] == []
    assert build_labels(slack)['ADDED in track 2'] == [(40, 60, 'ADDED 20.0s')]


def test_run_exports_diffs_and_writes_labels():
    pipe = FakePipe()
    seen = {}

    def fake_diff(p1, p2, refine_window_s):
        seen['window'] = refine_window_s
        return RESULT

    labels = run(pipe, window_s=12.0, diff_fn=fake_diff)
    cmds = pipe.commands
    exports = [c for c in cmds if c.startswith('Export2')]
    assert len(exports) == 2 and 'track1.wav' in exports[0]
    assert 'Track=0 ' in [c for c in cmds if c.startswith('Select')][0]
    assert 'Track=2 ' in [c for c in cmds if c.startswith('Select')][1]
    assert seen['window'] == 12.0
    assert cmds.count('AddLabel:') == 2
    assert pipe.names == ['REMOVED from track 1', 'ADDED in track 2']
    assert [tuple(lab) for lab in pipe.label_tracks[0]] == [
        (40, 50, 'REPLACED 10.0s -> 5.0s')]
    assert [tuple(lab) for lab in pipe.label_tracks[1]] == [
        (40, 45, 'REPLACED 10.0s -> 5.0s')]
    assert cmds.index('NewLabelTrack:') > cmds.index(exports[1])


def test_pipe_send_parses_reply_and_raises_on_failure():
    class Stream:
        def __init__(self, text):
            self.lines = text.splitlines(keepends=True)

        def write(self, s):
            pass

        def flush(self):
            pass

        def readline(self):
            return self.lines.pop(0) if self.lines else ''

    ok = AudacityPipe(Stream(''), Stream('hi\nBatchCommand finished: OK\n\n'))
    assert 'hi' in ok.send('X:')
    bad = AudacityPipe(Stream(''), Stream('nope\nBatchCommand finished: Failed!\n\n'))
    with pytest.raises(AudacityError):
        bad.send('X:')
