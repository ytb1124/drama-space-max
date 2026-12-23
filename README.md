# Compensation Filter Spatial Reconstruction

I wanted to know whether a small live venue could be made to sound like a concert hall during a real show. This repository holds the system I built for that: it uses measured impulse responses to bring the early sound and the reverb of a target hall into a different venue. The paper on it received the Outstanding Paper Presentation Award at the 5th Electroacoustics & Stage Sound Conference of the Acoustical Society of Korea (2026).

The system was developed for DIMA's Jiseong Hall, a roughly 200-seat live-band venue with a measured 500 Hz T30 of 0.39 s. The target was the University of York's Sir Jack Lyons Concert Hall, a roughly 350-seat classical concert hall with a published 500 Hz T30 of 1.89 s.

It does not recreate the whole sound field of the target hall. It corrects the first part of the response on each surround channel, then adds the target hall's reverb tail separately.

## System overview

```text
stage-rigged AB microphone pair
        ↓
six measured loudspeaker-to-microphone system paths
        ↓
per-channel FIR compensation filter generation in Python
        ↓
real-time convolution in Max/MSP
        ↓
six-channel surround loudspeaker output
```

The main PA carried the direct sound and primary mix balance. The surround system added the corrected initial response and target-hall reverberant energy around it.

The Python pipeline:

1. Loads the current-venue and target-hall impulse responses.
2. Resamples the target IR when the sample rates differ.
3. Aligns the direct arrivals with GCC-PHAT delay estimation.
4. Gates the relevant response region.
5. Calculates a regularized inverse filter instead of an unconstrained spectral division.
6. Limits correction primarily to 125 Hz-4 kHz.
7. Applies complex-response smoothing, passband masking, gain clipping, and peak limiting to reduce excessive boost and ringing.
8. Exports a WAV FIR for each measured surround channel.

The live implementation used a hybrid structure:

- The FIR compensation filter focused on the initial response, approximately the first 40 ms.
- The target-hall IR from approximately 200 ms onward was applied separately as a reverberation tail through Convology XT.
- Between about 40 and 200 ms, the two parts overlap as a transition. This region was not corrected or validated on its own.

## Evaluation

The six system paths were measured with the AB microphone pair rigged above the stage. The same pair fed the live system during the show, so the audience heard sound picked up by those microphones, filtered, and played through the surround loudspeakers. The center seat of the fourth row was the reference position for system alignment, not the position where the paths were measured.

For an offline check, I convolved each measured path with its own compensation filter. Early decay time at 500 Hz got longer on five of the six paths and shorter on the right rear path.

This check used the same recordings the filters were made from. It does not show how the system measured at the audience seats, or that it sounded the same as the target hall. No controlled listening test was conducted in this study.

Future evaluation should compare no correction, direct target-IR convolution, and the proposed method under matched conditions, then assess RT, EDT, C80, D50, energy-decay behavior, and listener responses.

## Requirements

- Max 9.0.7
- HISSTools, including `multiconvolve~`
- Convology XT VST3
- Python 3
- NumPy
- SciPy
- SoundFile

The Max patchers preserve paths from the original development machine. Before running the system on another computer, reselect the Python executable, scripts, input IRs, output locations, and media files in the Max interface.

## Python example

The principal FIR generator is `other/make_club_to_hall_fir_v31_plus3.py`. In the script interface, `--club` means the measured current-venue/system-path IR and `--hall` means the target-hall IR.

```bash
python3 other/make_club_to_hall_fir_v31_plus3.py \
  --club "/path/to/current-system-ir.wav" \
  --hall "/path/to/target-hall-ir.wav" \
  --out "/path/to/compensation-filter.wav" \
  --mode mono \
  --band_low 125 \
  --band_high 4000 \
  --reg_db -32 \
  --early_ms 40 \
  --late_ms 200 \
  --peak_limit_ir 0.95
```

The script writes the FIR as a WAV file and prints JSON-formatted diagnostic metrics. The repository also retains the original Max-driven workflow and experimental late-ratio code for documentation.

## Repository map

- `Drama space MAX.maxproj` - Max project entry point
- `patchers/` - FIR generation, downmix, compensation, and six-channel live system patchers
- `code/` - JavaScript and Node for Max helpers
- `other/` - Python FIR and IR conversion scripts
- `250930 hwacon2/IR/` - measured current-system-path IRs used for the six surround channels
- `250930 hwacon2/CF/` - generated channel-specific FIR compensation filters
- `data/` - Max and Convology XT snapshots
- `media/` and `final backup/` - selected reference images and representative outputs retained from the working archive

The public repository is a curated subset of the original 6.5 GB project archive. Duplicate media, intermediate renders, macOS metadata, and the large external IR library are not included.

## Publications

- [Research paper in English](docs/corrective-ir-paper-en.pdf) - *Compensation Filter Generation and Real-Time Convolution for Spatial Reconstruction*
- [Research paper in Korean](docs/corrective-ir-paper-ko.pdf) - *Generation of Compensation Filters and a Real-Time Convolution System for Spatial Reproduction*
- [Stage Sound Magazine Vol. 19 article in Korean](docs/corrective-ir-ssm-vol19-ko.pdf) - *Can We Make the Current Venue Sound Like Another Hall? Building a Spatial Reproduction System*

## Attribution and third-party material

The target-hall material is based on the Sir Jack Lyons Concert Hall dataset from the University of York AudioLab's OpenAIR library and remains subject to its original attribution and license terms. Max/MSP, HISSTools, Convology XT, and any other third-party software or assets remain subject to their respective owners' terms. Their inclusion or mention here does not relicense them.

## Rights

Copyright (c) Taebin Yoo. All rights reserved.

No open-source license is granted for the original code, patches, documentation, audio, or other project material in this repository. The repository is publicly available for viewing and academic reference; reuse, modification, or redistribution requires prior permission from the relevant rights holder.
