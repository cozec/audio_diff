# Audio Diff 

An implementation of audio comparison using mel-spectrograms and the Longest Common Subsequence (LCS) algorithm, demonstrated through three modification cases.

## Algorithm Overview

### Core Components

1. **Feature Extraction**
   - Mel-spectrogram conversion
   - Parameters:
     - n_mels: 128 (frequency bins)
     - hop_length: 512 (frame shift)
     - win_length: 2048 (frame size)
     - Sample rate: 16kHz

2. **Distance Calculation**
   - Frame-to-frame Euclidean distance
   - Distance matrix computation
   - Adaptive thresholding

3. **Sequence Alignment**
   - LCS algorithm implementation
   - Dynamic programming approach
   - Matching path identification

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

![Word replacement: "the big cat" → "the small cat"](plots/demo_replacement.png)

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

![Word insertion: "the cat" → "the big cat"](plots/demo_insertion.png)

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

![Word deletion: "the big cat" → "the cat"](plots/demo_deletion.png)

*Word deletion: "the big cat" → "the cat". Green lines connect matched frames between the original (top, blue) and modified (bottom, red) waveforms.* 

## Visualization Outputs

### 1. Waveform Connections
**Purpose:** Show temporal alignment
- Dual waveform display
- Matching point connections
- Color-coded segments
  - Green: Matching
  - Red: Modified
  - Gray: Connections

![Waveform connections](plots/demo_replacement.png)

*Waveform connections (word-replacement demo).*

### 2. Distance Matrix
**Purpose:** Display similarity patterns
- Frame-level distances
- Alignment path
- Modification regions

![Distance matrix with per-axis similarity distributions](plots/viz_distance_matrix.png)

*Distance matrix with per-axis similarity distributions (word-replacement demo).*

### 3. Alignment Analysis
**Purpose:** Detailed matching visualization
- Temporal correspondence
- Segment boundaries
- Modification highlights

![Alignment path over the distance matrix; green = common, red = unique segments](plots/viz_alignment_analysis.png)

*Alignment path over the distance matrix; green = common, red = unique segments (word-replacement demo).*

### 4. Distance Histogram
**Purpose:** Threshold analysis
- Distance distribution
- Similarity patterns
- Threshold selection

![Histogram of frame-to-frame distances with the similarity threshold](plots/viz_distance_histogram.png)

*Histogram of frame-to-frame distances with the similarity threshold (word-replacement demo).*

## Technical Details

### Audio Processing
