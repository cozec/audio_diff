# Audio Diff 

**Find what was cut, added or replaced between two versions of an audio file** (for example an uncut and a cut edition of a movie, or a recording before and after editing), and see the result as timestamps, plots or labels in Audacity.

## Quick start

```bash
pip install audio-diff-lcs    # Python 3.10+

# short clips (seconds to a minute or two)
audio-diff original.wav edited.wav

# long recordings (up to hours): fingerprint anchors + LCS refinement
audio-diff-long original.wav edited.wav --plot diff.png
```

From a clone instead: `pip install -e .`. See [Long Recordings](#long-recordings-eg-a-2-hour-movie) for the long-file algorithm and [Audacity](#audacity) for showing the edits as labels in Audacity. The word demos (`create_demo_*.py`) also need `pip install "audio-diff-lcs[demos]"`. Licensed under MIT; run the tests with `pip install -e ".[test]" && pytest`.

An implementation of audio comparison using mel-spectrograms and the Longest Common Subsequence (LCS) algorithm, demonstrated through three modification cases.

## Algorithm Overview

### Core Components

1. **Feature Extraction**
   - Mel-spectrogram conversion
   - Parameters:
     - n_mels: 128 (frequency bins)
     - n_fft: 2048 (FFT size)
     - hop_length: 160 (frame shift, 10 ms)
     - win_length: 400 (frame size, 25 ms)
     - Sample rate: 16kHz

2. **Distance Calculation**
   - Frame-to-frame Euclidean distance
   - Distance matrix computation
   - Fixed similarity threshold (1.0)

3. **Sequence Alignment**
   - LCS algorithm implementation
   - Dynamic programming approach
   - Matching path identification

### Pipeline

```mermaid
flowchart TD
    A[Original audio] --> C[Mel-spectrogram<br/>dB + normalize]
    B[Modified audio] --> D[Mel-spectrogram<br/>dB + normalize]
    C --> E[Frame-to-frame<br/>Euclidean distance matrix]
    D --> E
    E --> F{distance ≤ threshold?}
    F -- yes --> G[LCS table:<br/>diagonal, +1 match]
    F -- no --> H[LCS table:<br/>carry max of up / left]
    G --> I[Backtrack path]
    H --> I
    I --> J[Segments:<br/>common / unique_1 / unique_2]

    style F fill:#fef3c7,stroke:#334155
    style G fill:#dcfce7,stroke:#16a34a
    style H fill:#fee2e2,stroke:#dc2626
    style J fill:#ede9fe,stroke:#334155
    linkStyle 5 stroke:#16a34a,stroke-width:2px,color:#16a34a
    linkStyle 6 stroke:#dc2626,stroke-width:2px,color:#dc2626
```

### Algorithm on the word-replacement demo

![Algorithm overview](https://raw.githubusercontent.com/cozec/audio_diff/main/plots/algo_overview.png)

*Left to right: mel-spectrograms of both clips, the frame-to-frame distance matrix, the thresholded match mask (black = frames treated as equal), and the LCS table with the backtracked path. Diagonal runs are common segments; the vertical and horizontal runs mark the replaced word ("big" → "small").*

## Demo Cases

### 1. Word Replacement [checkout: demo_replacement.ipynb]
**Purpose:** Demonstrate word substitution while maintaining context

**Implementation:**
- Original: "the big cat"
- Modified: "the small cat"
- Process:
  1. Generate audio segments
  2. Add 200ms silence between words
  3. Compare sequences
  4. Identify replaced segment

**Expected Results:**
- Matching segments at start/end
- Different segment in middle
- Preserved timing structure

!python create_demo_replacement.py

![Word replacement: "the big cat" → "the small cat"](https://raw.githubusercontent.com/cozec/audio_diff/main/plots/demo_replacement.png)

*Word replacement: "the big cat" → "the small cat". Green lines connect matched frames between the original (top, blue) and modified (bottom, red) waveforms.*

### 2. Word Insertion [checkout: demo_insertion.ipynb]
**Purpose:** Demonstrate word addition between existing words

**Implementation:**
- Original: "the cat"
- Modified: "the big cat"
- Process:
  1. Generate base audio
  2. Insert new word
  3. Add silence buffers
  4. Analyze timeline expansion

**Expected Results:**
- Matching segments before/after insertion
- New segment identified
- Timeline shift detection

!python create_demo_insertion.py

![Word insertion: "the cat" → "the big cat"](https://raw.githubusercontent.com/cozec/audio_diff/main/plots/demo_insertion.png)

*Word insertion: "the cat" → "the big cat". Green lines connect matched frames between the original (top, blue) and modified (bottom, red) waveforms.*

### 3. Word Deletion [checkout: demo_deletion.ipynb]
**Purpose:** Demonstrate word removal from sequence

**Implementation:**
- Original: "the big cat"
- Modified: "the cat"
- Process:
  1. Generate full sequence
  2. Remove middle word
  3. Maintain silence buffers
  4. Analyze timeline compression

**Expected Results:**
- Matching segments preserved
- Deleted segment identified
- Timeline compression detected

!python create_demo_deletion.py

![Word deletion: "the big cat" → "the cat"](https://raw.githubusercontent.com/cozec/audio_diff/main/plots/demo_deletion.png)

*Word deletion: "the big cat" → "the cat". Green lines connect matched frames between the original (top, blue) and modified (bottom, red) waveforms.* 

## Visualization Outputs

The plots below come from `compare_audio_mel.py` on the short word-replacement demo.

### 1. Waveform Connections
**Purpose:** Show temporal alignment
- Dual waveform display
- Matching point connections
- Color-coded segments
  - Green: Matching
  - Red: Modified
  - Gray: Connections

![Waveform connections](https://raw.githubusercontent.com/cozec/audio_diff/main/plots/demo_replacement.png)

*Waveform connections (word-replacement demo).*

### 2. Distance Matrix
**Purpose:** Display similarity patterns
- Frame-level distances
- Alignment path
- Modification regions

![Distance matrix with per-axis similarity distributions](https://raw.githubusercontent.com/cozec/audio_diff/main/plots/viz_distance_matrix.png)

*Distance matrix with per-axis similarity distributions (word-replacement demo).*

### 3. Alignment Analysis
**Purpose:** Detailed matching visualization
- Temporal correspondence
- Segment boundaries
- Modification highlights

![Alignment path over the distance matrix; green = common, red = unique segments](https://raw.githubusercontent.com/cozec/audio_diff/main/plots/viz_alignment_analysis.png)

*Alignment path over the distance matrix; green = common, red = unique segments (word-replacement demo).*

### 4. Distance Histogram
**Purpose:** Threshold analysis
- Distance distribution
- Similarity patterns
- Threshold selection

![Histogram of frame-to-frame distances with the similarity threshold](https://raw.githubusercontent.com/cozec/audio_diff/main/plots/viz_distance_histogram.png)

*Histogram of frame-to-frame distances with the similarity threshold (word-replacement demo).*

## Technical Details

### Audio Processing

## Long Recordings (e.g. a 2-hour movie)

`compare_audio_mel.py` builds an `m x n` frame matrix, so it only suits short clips.
`long_audio_diff.py` handles hours of audio by working coarse to fine:

1. **Anchor:** fingerprint both files (spectral peak pairs) and vote on the time offset `t2 - t1`; each offset with enough votes is a common segment.
2. **Chain:** keep the heaviest monotonic chain of segments; offset changes are cuts or insertions.
3. **Refine:** run the mel + LCS comparison only in a +/-20 s window around each boundary.

![Long recording algorithm: fingerprint votes, offset histogram, boundary refinement](https://raw.githubusercontent.com/cozec/audio_diff/main/plots/long_algo_overview.png)

*Same 45-minute recording. (1) Equal fingerprint hashes plotted as time vs offset: common audio forms horizontal lines, chance matches scatter. (2) The offset histogram has one peak per constant-offset segment. (3) LCS runs only in a +/-20 s window around a boundary; the last dense on-offset match gives the cut (1000.3 s, true edit 1000 s). Reproduce with `audio-diff-plot original.wav edited.mp3 out.png --segment 1 --edge end --true-cut 1000`.*

```bash
audio-diff-long original.wav edited.wav
```

On a synthetic 2-hour file with two cuts it finished in about 12 s and located both. Boundaries are accurate to roughly 0.5 s, and gaps shorter than 1 s are not reported. On a real 45-minute recording with a 60 s cut, a 3 s cut and a 20 s insertion (plus gain change and MP3 re-encoding) the boundaries came out within about 2 s; the window is a speed/accuracy trade-off (`--window`: 5 s is fast but left errors of 10-40 s, 20 s took 37 s for four edits, and cost grows with the square of the window per boundary). Movie files other than WAV need ffmpeg available to librosa. Both files are loaded into memory (about 0.46 GB per 2 hours at 16 kHz). Run the test with `pytest tests/test_long_audio_diff.py`.

Add `--plot segments.png` to save a segment map and offset-step plot. Below: a 45-minute recording with a 60 s cut, a 3 s cut and a 20 s insertion (the offset steps are the edits; the small red marks are boundary slack of a few seconds):

![Long recording diff: segment map and offset steps](https://raw.githubusercontent.com/cozec/audio_diff/main/plots/long_audio_diff.png)

### Audacity

`audacity_diff.py` runs the long-recording diff on two tracks of the open Audacity project and writes the result back as one label track (on the first track's timeline). Audacity cannot run the algorithm itself (Nyquist has no numpy/librosa), so the script drives a running Audacity through its `mod-script-pipe` module.

1. In Audacity: Preferences > Modules > `mod-script-pipe` = Enabled, then restart Audacity.
2. Open the original and the edited audio as two tracks in one project.
3. Run `audio-diff-audacity` (add `--track1 0 --track2 2` to pick tracks by project position, `--window 20` for the refinement window).

A gap that is long in both files (a substitution) gets the same `REPLACED a s -> b s` label on both tracks. Result: two label tracks, `REMOVED from track 1` (spans of the original that were cut, on the original's timeline) and `ADDED in track 2` (spans that were inserted, on the edited track's timeline). Spans shorter than 5 s are hidden (mostly boundary slack; change with `--min-span`). Add `--show-same` to also label the stretches common to both. Audacity cannot colour labels or overlay audio, and scripting cannot reorder tracks, so the label tracks appear at the bottom of the project. Status: tested against a live Audacity 3.7.8 (45-minute pair; labels land on the right spans) and against a fake pipe (`pytest tests/test_audacity_diff.py`).
