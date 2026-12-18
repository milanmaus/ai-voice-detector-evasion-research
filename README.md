# VAI · Audio deepfake detector evasion research

[Deutsch](README.de.md) · [Run the demo](#run-the-demo) · [Evaluation protocol](#evaluation-protocol) · [![Tests](https://github.com/milanmaus/ai-voice-detector-evasion-research/actions/workflows/test.yml/badge.svg)](https://github.com/milanmaus/ai-voice-detector-evasion-research/actions/workflows/test.yml)

**When does an AI voice detector flag a synthetic recording but classify a processed copy of the same recording as human?** We study this change in decision, known here as *detector evasion*, to understand what evidence the detector relies on and how to reduce missed detections without increasing false alarms.

VAI is a Python test suite for controlled, offline experiments. It generates paired audio samples. A separate detector supplies the scores. **Research status** · The measurements below describe changes to the audio signal. We have yet to demonstrate evasion on a specific detector.

The [research license](LICENSE) permits local, noncommercial testing. Use only recordings and systems you have permission to evaluate. Do not impersonate others, commit fraud or bypass access controls. [Report security issues privately](SECURITY.md).

## What changes in 230 milliseconds?

The [demo](demo.py) generates nine vowel sounds. Between the third and fourth, every sample is zero for 230 ms. The shaded region shows that same pause after each processing chain.

![Signal levels over time. The original pause is silent. A and B have decaying tails, while C has background noise and brief gaps.](docs/pause.svg)

Modes A and B carry energy from the preceding vowel into the pause. Mode C adds a noise floor interrupted by short dropouts. The numbers on the right measure the level across the entire pause in dBFS. They tell us how the signal changed. Whether a detector uses that part of the recording is a separate question.

<details>
<summary>Measurement method and reproduction</summary>

After [installation](#run-the-demo), run these commands from the repository root with no local impulse responses. Skip the first line if you already saved the supplied demo.

```sh
python demo.py
for mode in A B C; do
  python augment_speech.py --input demo.wav --output "outputs/$mode.wav" --mode "$mode" --seed 42
done
```

All four files contain 96,000 mono PCM samples at 24 kHz. The traces show RMS levels in consecutive 5 ms windows, with a display floor of −90 dBFS. The summary uses the original samples in `[1.22 s, 1.45 s)`, including zeros. Digital silence has a level of −∞ dBFS.

```python
import numpy as np
import soundfile as sf

for path in ["demo.wav", "outputs/A.wav", "outputs/B.wav", "outputs/C.wav"]:
    audio, rate = sf.read(path)
    pause = audio[round(1.22 * rate):round(1.45 * rate)]
    rms = np.sqrt(np.mean(pause ** 2))
    dbfs = 20 * np.log10(rms) if rms else -np.inf
    print(f"{path}  {dbfs:.1f} dBFS")
```

The figure uses the default settings, seed 42, a synthetic room response, fast-mp3-augment 0.2.0 and SoundFile 0.14.0 with libsndfile 1.2.2 (Ogg Vorbis). The demo is a signal-processing example. Evaluating detection requires labeled human and generated speech.

</details>

## How a detector makes a decision

A speech recognizer asks what was said. An audio deepfake detector estimates whether a voice was recorded from a person or generated or converted by a model.

1. **Represent the sound.** Classical systems divide speech into short frames and summarize the spectral shape with features such as LFCCs or CQCCs. The [ASVspoof 2021 baselines](https://www.isca-archive.org/asvspoof_2021/yamagishi21_asvspoof.pdf) include separate statistical models for human and synthetic speech. Their relative likelihoods provide a score.
2. **Combine evidence.** Neural detectors can learn features from the waveform. [AASIST](https://arxiv.org/abs/2110.01200) relates patterns across frequency bands and time. Other systems fine-tune a pretrained speech encoder such as [wav2vec 2.0](https://www.isca-archive.org/odyssey_2022/tak22_odyssey.html) for the classification task.
3. **Apply a threshold.** Suppose higher scores mean stronger evidence of synthesis. A synthetic clip flagged before processing but falling below the same threshold afterward is a **new false negative**. An already missed clip does not count as a new miss. For example, a score of 0.8 only means an 80% probability if the system has been calibrated that way.

## Why a detector can miss synthetic speech

Training data can reward shortcuts. If human recordings mostly come from calls and synthetic examples arrive as pristine exports, a classifier can learn to associate a channel with a label. [Müller et al.](https://www.isca-archive.org/asvspoof_2021/muller21_asvspoof.html) found that leading silence duration alone predicted labels surprisingly well in an ASVspoof dataset. Their finding concerns **duration at the start** of clips. Our example measures **energy between vowels**.

Each [VAI chain](augment_speech.py) tests a different hypothesis. Effects can vary across detectors, as seen in [comparative robustness research](https://arxiv.org/abs/2503.17577).

| Mode | What VAI changes | What a paired test can reveal |
| --- | --- | --- |
| **A · Room** | Room impulse response → MP3 → spectral gate | Reverberation spreads energy over time and the gate attenuates quiet frequency components. Does the decision depend on faint details that disappear? |
| **B · Codec** | Synthetic reverb → lossy encoding and decoding | The codec changes how much spectral detail survives. Do scores track the recording channel even when the voice is unchanged? |
| **C · Channel** | Room tone → pink noise on active frames → brief zeroed frames | Noise changes quiet intervals and dropouts break continuity. Does the model mistake missing evidence for evidence of a human voice? |

A change in the decision tells us about the **whole chain**. To attribute it to a single stage, compare matched controls. For example, setting packet loss to zero in C leaves both noise sources active.

## Evaluation protocol

1. **Build matched pairs.** Use recordings you have permission to evaluate, with known human, text-to-speech and voice-converted origins. Give every source a stable ID. Keep each source and its variants in one data split. Reserve unseen speakers and generators for the final test.
2. **Freeze the experiment.** Select the threshold on development data. Fix the model, preprocessing, conditions and seeds before scoring. Use an unmodified mono PCM reference and apply the same conditions to both classes. Keep all runs.
3. **Score each pair.** Record the source ID, label, model version, threshold, mode, settings, seed, codec backend and both scores. Count unreadable files and abstentions separately. Check that the words are still intelligible.
4. **Report both error directions.** For each condition, report the fraction of synthetic clips missed and the fraction of human clips falsely flagged, alongside their clean baselines. Show counts and uncertainty by speaker or source. Multiple seeds for one utterance are repeated measurements.

**Measuring evasion.** For each condition, start with the synthetic originals the detector correctly flagged. Report the fraction whose processed copies it explicitly classified as human at the same threshold. A lower score alone, an unreadable file or a refusal to classify does not count as evasion.

**Worked example with hypothetical counts.** Out of 100 synthetic clips, a detector initially flags 90. Processing causes nine of those 90 to be missed and four earlier misses to be caught. The evasion rate in this example is **9/90 = 10%**. The overall miss rate moves from **10% to 15%**. Counting only the net change hides four decisions that moved in the other direction.

## How to improve a detector

| Observation | Change to test | How to check it helped |
| --- | --- | --- |
| Scores follow the channel in both classes | Balance codecs, rooms and noise across both labels during training. | Hold out entire codec families and rooms. Check both errors on clean and processed clips. |
| Silence or recording boundaries dominate predictions | Match padding distributions and compare full-clip, speech-only and pause-only baselines. | Check whether pause-only predictions lose their advantage while performance on unseen speakers holds up. |
| Decisions change on intelligible copies of the same utterance | Train on paired originals and processed copies with a shared label. Test an extra loss term for disagreement between their scores. | Compare with ordinary augmentation on unseen channels and generators. Check for lost sensitivity to synthesis. |
| A few missing frames dominate the result | Compare decisions across multiple speech segments and flag clips with too little usable speech for review. | Report the share of clips receiving a decision alongside error rates. |
| Scores shift together while class separation holds | Recalibrate on representative development audio and freeze the revised threshold. | Recheck misses at a fixed false-alarm budget on an untouched test set. |

## Run the demo

Use Python 3.11 or 3.12. The default installation runs on CPU.

```sh
git clone https://github.com/milanmaus/ai-voice-detector-evasion-research.git
cd ai-voice-detector-evasion-research
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python serve_ui.py
```

On Windows, use `py -3.11 -m venv .venv` and activate with `.venv\Scripts\Activate.ps1` in PowerShell.

Open [127.0.0.1:8000](http://127.0.0.1:8000), select a mode and click **Run augmentation**. Start the original, then play the processed track to switch at the same position. Save the WAV or copy the generated CLI command. Keep the server on the default loopback address for local use.

![VAI comparing original and processed waveforms with the settings and corresponding CLI command](docs/workspace.png)

- **Audio.** PCM WAV is the simplest input. Other formats depend on installed decoders. VAI averages channels to mono and writes 16-bit PCM WAV at the original rate and frame count. A codec can still shift sounds within the clip.
- **Repeatability.** The CLI logs the seed and the UI includes it in the output filename. Keep the source, dependencies, options and backend fixed. Mode A looks in `impulse_responses/` or `--ir-dir` and generates a response if none is available. See [Mode B](MODE_B.md) for codec selection and fallbacks.
- **Development.** Run `python augment_speech.py --help` for options and `python -m unittest discover -s tests -v` for the audio and HTTP tests. The [browser UI](web/) has no build step. For bug reports, use the synthetic demo and remove personal data from commands and logs. Include the seed and codec backend.
