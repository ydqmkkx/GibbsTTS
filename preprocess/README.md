# Emilia preprocessing

[emilia.py](emilia.py) streams English and Mandarin Chinese speech from [Emilia](https://huggingface.co/datasets/amphion/Emilia-Dataset). It filters utterances, converts transcripts to phoneme IDs, resamples audio to 24 kHz, and encodes it with the MaskGCT acoustic codec. Each run writes one Arrow file.

## How we prepared Emilia for pretraining

### Language labels

We use [transcript-based language detection](../text/phonemize.py) to distinguish English-only (`en`), Mandarin-only (`zh`), and code-switched (mixed) utterances. These labels are approximate. Each selects a separate learned [language embedding](../models/estimator.py) that conditions GibbsTTS during pretraining.

For example, an utterance such as “请打开 Wi-Fi” in the Chinese split stays in that split but receives the mixed label. The directory records the source split, while the label describes the utterance.

### Filtering transcript errors

We adopted the exclusion lists, character filters, and repetition checks from [F5-TTS’s Emilia preprocessing script](https://github.com/SWivid/F5-TTS/blob/ed2b541e9621f7f43f3cb8cee24d5ff50e59077e/src/f5_tts/train/datasets/prepare_emilia.py). We also compare the phoneme sequence length with the number of acoustic codec frames.

```python
            if len(phone) >= length:
                continue
```

Here, `length` is the number of time steps in the codec output (`codes.shape[0]`). We keep an utterance only if its phoneme sequence is strictly shorter than its acoustic token sequence.

Transcription errors can introduce repeated or spurious text into a short recording. We suspect this length check alone would catch many of the same cases as the repetition filters. 

### Data sharding

To reduce data-loading latency, we split the preprocessed data into Arrow files and train on one shard at a time. Each epoch, [EmiliaShardSampler](../datas/dataset.py) shuffles the English and Chinese file lists separately. The [training loop](../train_multi_node.py) loads one group of files from both splits and builds length buckets for that shard before training on it. This lets training start before we have grouped the entire corpus by length.

## Running the sample

Follow the [installation instructions](../README.md#environment-and-installation) and [download the MaskGCT codec weights](../README.md#download-pre-trained-weights). The script requires a CUDA-enabled GPU and access to Emilia. Check that the `cache_dir` path in `load_dataset` is writable on your machine.

The script reads only the first 100 examples of the selected split with `dataset.take(100)`. To process all 100, set `--id` to 0 and `--size` to 100. The default size of 300,000 exceeds the available sample.

| Argument | Meaning |
| --- | --- |
| `--language` | Source split. Choose `en` for English or `zh` for Mandarin. |
| `--id` | Zero-based chunk index. The script computes the starting offset as `args.id * args.size`. |
| `--size` | Number of input examples before filtering. The entire chunk must fit within the first 100 examples. |
| `--arrow_path` | Output Arrow file. Use a separate file for each split and chunk. |

### Arrow output

In [the preprocessing loop](emilia.py#L192-L211), `phonemize(text)` returns phonemes and a language label. The script converts the phonemes to integer IDs with `cleaned_text_to_sequence` and encodes the 24 kHz waveform with `codec.encode`. For each retained utterance, [`writer.write(line)`](emilia.py#L209-L210) writes one row with the following fields.

| Arrow field | Source in [emilia.py](emilia.py) |
| --- | --- |
| `id` | Emilia utterance ID from `data['json']['id']`, stored in `filename`. |
| `language` | Utterance label returned by `phonemize` (`en`, `zh`, or mixed). |
| `text` | Transcript passed to `phonemize`, including any punctuation normalization. |
| `phone` | Sequence of phoneme IDs returned by `cleaned_text_to_sequence`. |
| `token` | Acoustic codes in `codes`, with one row per codec frame and one column per codebook. |
| `token_length` | Number of codec frames, computed as `length = codes.shape[0]`. |

## Before training

The current sample script limits each split to 100 examples and reuses the source language variable for the label returned by `phonemize`. For full preprocessing, read the stream in chunks and keep the source split separate from the detected label.

Check the label conventions in [the training loader](../datas/dataset.py). It expects uppercase EN and ZH, while the script writes lowercase en and zh. Both use mixed for code-switched speech.

Point the [training configuration](../config.py) to the parent directory of the English and Chinese splits. Keep only Arrow files in each split directory. The default loader reads 20 files per split for each of three training shards, so each split needs at least 60 files.
