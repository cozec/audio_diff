"""Synthetic end-to-end test for ``long_audio_diff`` (no network needed)."""
import numpy as np

from audio_diff.long_audio_diff import SR, diff_long_audio
import soundfile as sf


def make_notes(seconds, rng):
    """Random chord bursts: spectrally rich, non-repeating test audio."""
    note = int(0.25 * SR)
    t = np.arange(note) / SR
    env = np.exp(-6 * t)
    out = []
    for _ in range(int(seconds / 0.25)):
        freqs = rng.uniform(200, 4000, 3)
        out.append(sum(np.sin(2 * np.pi * f * t) for f in freqs) * env / 3)
    return np.concatenate(out).astype(np.float32)


def test_cuts_and_insertion(tmp_path):
    """Two cuts and one insertion are located within 0.75 s."""
    rng = np.random.default_rng(0)
    orig = make_notes(600, rng)
    s = lambda sec: int(sec * SR)
    insert = make_notes(8, rng)
    mod = np.concatenate([orig[:s(100)], orig[s(120):s(300)],
                          orig[s(305):s(400)], insert, orig[s(400):]])
    mod = 0.7 * mod + 0.005 * rng.standard_normal(len(mod)).astype(np.float32)
    sf.write(tmp_path / 'a.wav', orig, SR)
    sf.write(tmp_path / 'b.wav', mod, SR)

    res = diff_long_audio(tmp_path / 'a.wav', tmp_path / 'b.wav')

    expected_unique_1 = [(100, 120), (300, 305)]
    assert len(res['unique_1']) == 2, res['unique_1']
    for (a, b), (ea, eb) in zip(res['unique_1'], expected_unique_1):
        assert abs(a - ea) < 0.75 and abs(b - eb) < 0.75, res['unique_1']
    assert len(res['unique_2']) == 1, res['unique_2']
    a, b = res['unique_2'][0]
    assert abs(a - 375) < 0.75 and abs(b - 383) < 0.75, res['unique_2']


if __name__ == '__main__':
    import pathlib
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        test_cuts_and_insertion(pathlib.Path(d))
    print('ok')
