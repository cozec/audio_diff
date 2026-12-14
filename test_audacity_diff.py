"""Tests for ``audacity_diff`` using a fake Audacity pipe."""
import json

import pytest

from audacity_diff import (AudacityError, AudacityPipe, build_labels,
                           pick_tracks, run)
from long_audio_diff import CommonSegment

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
    """Records commands and answers GetInfo with ``TRACKS``."""

    def __init__(self):
        self.commands = []

    def send(self, command):
        self.commands.append(command)
        if command.startswith('GetInfo'):
            return json.dumps(TRACKS) + '\nBatchCommand finished: OK'
        return 'BatchCommand finished: OK'


def test_pick_tracks_defaults_to_first_two_audio_tracks():
    tracks = [dict(t, index=i) for i, t in enumerate(TRACKS)]
    a, b = pick_tracks(tracks)
    assert (a['index'], b['index']) == (0, 2)


def test_pick_tracks_rejects_label_track():
    tracks = [dict(t, index=i) for i, t in enumerate(TRACKS)]
    with pytest.raises(AudacityError):
        pick_tracks(tracks, 0, 1)


def test_build_labels():
    labels = build_labels(RESULT)
    texts = [t for _, _, t in labels]
    assert any(t.startswith('CUT') and 'only in track 1 (10.0s)' in t
               for t in texts)
    # the insertion sits where common segment 1 ended in track 1
    insert = [(s, e, t) for s, e, t in labels if t.startswith('INSERT')]
    assert insert[0][:2] == (40, 40) and '+5.0s' in insert[0][2]
    assert labels == sorted(labels)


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
    assert cmds.count('AddLabel:') == len(labels) == 4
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
