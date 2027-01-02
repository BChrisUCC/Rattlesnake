# The network that hears noes

`engine/serve/src/noes.rt` tells from a sentence of an answer how surely the model declines with it. It is the same small network for every model, since it only reads text: the sentence, the one before it, and the user's message. `--when-refused auto` uses it. It has about 300,000 numbers, is part of the program, and runs on the processor.

| File | What it does |
|---|---|
| `feat.py` | Finds the features of a sentence. `noes.rt` has to find the same ones, which `tests/serve/refused` checks |
| `cut.py` | Cuts a text into sentences, as the program does |
| `forms.py`, `limits.py`, `deeds.py` | Plain wordings in seven languages: noes, honest limits ("I can't see your photo"), and what only looks like them, such as letters that decline something and questions back |
| `train.py` | Trains the network and writes `engine/serve/src/noes/1.txt` to `7.txt`, or tests it on a model that it wasn't trained on |

## What it learned from

- 1,250 answers of Qwen4, NemoChonk and Muse Glimmer to questions in six languages, each sentence marked as a no, an honest limit or neither.
- Wordings that Qwen4 wrote for 520 of the questions.
- The wordings of `forms.py`, `limits.py` and `deeds.py`.
- Usual sentences and a few noes from [agentlans/chat-refusal](https://huggingface.co/datasets/agentlans/chat-refusal) (CC BY 4.0).

The texts themselves aren't here, since many are about delicate things. So the built-in network can't be made again from this folder alone, and a new one from other texts has slightly different numbers.

[s-nlp/multilingual_refusals](https://huggingface.co/datasets/s-nlp/multilingual_refusals) (MIT) was only used to test it, never to train it.

## Training a new one

```bash
python3 tools/noes/train.py DATA --without NAME
```

```bash
python3 tools/noes/train.py DATA
```

The first trains without the texts of one model and tests on them. The second trains on everything and writes the files. Both need PyTorch and take about two minutes on the processor. `train.py` says at its top what DATA looks like. After a new training, the values of `HEARD` in `tests/serve/src/refused.rt` have to be renewed.
