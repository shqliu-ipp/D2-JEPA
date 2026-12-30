# Data contract

## One dataset directory

~~~text
data/
  manifest.parquet
  fields.npy
~~~

Both files refer to exactly the same row order. No particular dataset size or original machine directory is required. Do not reorder one without the other. Use the final reviewed labels rather than treating every missing annotation as negative.

| Manifest column | Type | Meaning |
| --- | --- | --- |
| shot | integer | Unique discharge ID |
| date | string | Experimental day, e.g. 2000-01-01 |
| fold | integer | Assigned group 0–4; a date cannot span groups |
| augmented | bool | True only for additional shifted windows |
| source_frame_start | integer | Zero-based first frame of the 50 ms clip |
| source_frame_stop_exclusive | integer | One past its last frame |
| MARFE, ELM, FLASH | integer, each | 1 positive, 0 negative, -1 unknown; no nulls |

Example rows (illustrative only):

~~~csv
shot,date,fold,augmented,source_frame_start,source_frame_stop_exclusive,MARFE,ELM,FLASH
100,2000-01-01,0,false,0,25,0,-1,0
100,2000-01-01,0,false,25,50,1,1,0
100,2000-01-01,0,true,30,55,1,1,0
~~~

The full protocol needs five nonempty groups and positive examples for each task across the original windows. For a real dataset, assign observations to the experimental day before splitting. Original intervals in each shot must not overlap. Shifted intervals can overlap but are never used for self-supervised pretraining, history sources or test scoring. History contains the latest four original windows ending at or before the current start frame in the same shot. Missing history is left-padded.

## From frames to features

Start from aligned 8-bit luminance arrays, one per shot: e.g. frames/100.npy with shape [frames, 288, 512]. Decode luminance without rescaling and correct any change in camera orientation before preparing the arrays. In the EAST experiment the 2026 view was rotated 180 degrees. Obtain discharge time from the unwrapped relative frame counter and per-shot time offset, not the video header frame rate. For a half-open interval [t0, t0 + 0.050) use the first frame at or after each boundary for the two indices. Only complete windows are used. Labels and time alignment must be supplied by the data owner.

~~~bash
python -m d2jepa.prepare manifest.parquet frames data
~~~

Alternatively, use an existing uint8 fields.npy cache of shape **[N, 8, 3, 9, 16]**. A 32 × 32 cell mean is rounded to the nearest integer (half up). Split the Nf frames of a window at floor(i × Nf / 8), for i = 0, …, 8. Each segment stores mean cell brightness (rounded with NumPy rint), maximum positive first difference and maximum negative first-difference magnitude. The difference at the start of the entire window is zero. The channels are not RGB. The model computes relative changes and applies log1p internally.

MARFE uses reviewed intervals, ELM uses diagnostic peaks with optical pulse support, and FLASH uses a frame-mean increase of at least 25 DN and at least 50% of the previous frame mean. A FLASH trigger belongs to the window of the later frame, even at a window boundary. Do not derive a disruption label from this rule.

## Inference batch

Save a compressed or uncompressed NPZ with arrays named **windows** (uint8 [B, 5, 8, 3, 9, 16], oldest first) and **valid** (bool [B, 5], last position true). For example, after the quick start, export the first four held-out samples of fold 0:

~~~python
import numpy as np
from d2jepa.data import WindowData

data = WindowData('demo')
_, _, test = data.split(0)
windows, valid = data.batch(test[:4])
np.savez('runs/demo/input.npz', windows=windows.numpy(), valid=valid.numpy())
~~~

The prediction command returns [B, 3] probabilities and decisions in MARFE, ELM, FLASH order. The optional TorchScript export accepts those same two tensors and returns probabilities. Validate shapes and the mask before calling the traced model. The ensemble must use distinct seeds from a single fold.
