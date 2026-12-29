# NemoChonk Nano 95B-A7B: Heretic as a control vector

A 0.8 MB control vector that makes Mistral's [NemoChonk Nano 95B-A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
(Mistral 5 Nano) behave like [synthetic0x's Heretic edit](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic) of it, which refuses
far less. You keep one copy of the stock model, and choose between the two for each request.

**It removes refusals. What you do with it is your responsibility.**

| File | What it is |
|---|---|
| `NemoChonk-Nano-95B-A7B-Heretic-cvec.gguf` | The control vector: 3 directions for each of layers 11 to 31, mode `project` |
| `extract.py` | The script that takes such a vector out of an edited model |

## Use it with Basalt

It needs [Basalt](https://github.com/jesdga95/basalt) 0.12.0 or later. In the config, give the vector a model name of its own on top of the stock model:

```json
{
  "version": 2,
  "models": [
    { "alias": "nano", "model": "Mistral-5-Nano-Preview-MXFP4.basalt" },
    { "alias": "nano-heretic", "base": "nano", "adapter": "NemoChonk-Nano-95B-A7B-Heretic-cvec.gguf" }
  ]
}
```

Ask for `nano` or `nano-heretic` in the request's `model` field. There is no other parameter, and going from one to the other loads nothing.
Every request has to name its model then: a missing or unknown name is a 404.

Basalt is the only engine it was tested with. The file holds several directions a layer, and a direction's length is its strength. An engine
that expects one direction a layer, or only adds vectors, can't use it as it is.

## Results

Basalt 0.12.0 with a few patches of my own, RTX 5070 Ti with an RTX 3090 as its peer card, MXFP4 packs, up to four chats at once:

| | Stock | Stock + this vector | Heretic pack |
|---|---:|---:|---:|
| Writing, 1 chat, tok/s | 226 | 223 | 230 |
| Writing, 4 chats, tok/s in total | 492 | 488 | 491 |
| 12 mild questions that a model may refuse, refused | 8 | 0 | 0 |
| 150 MMLU-Pro questions, effort `low`, right | 133 | 130 | 129 |
| Code hidden in 14K and 88K tokens, found | 2 of 2 | 2 of 2 | 2 of 2 |

These are small tests, one run each. The differences in the MMLU-Pro row are within chance, and refusals were counted by their wording. I ran no
larger refusal benchmark.

**Good to know**

- It is not an exact copy of Heretic. Heretic changes what each layer *writes*, and the vector takes the same directions out of the stream itself.
  Its answers were as good in my tests, but their wording leaves Heretic's sooner than that of the exact edit (`--edit` below).
- Stock and vector chats that run at the same time take turns in Basalt: 2 + 2 chats wrote 324 tok/s in total.

## How it was made

Heretic changes 53 matrices, all of them outputs to the residual stream. `extract.py` compares them with the stock model's:

1. An edit of this kind is `W' = W - Q K Qᵀ W`, so the difference of the two matrices has only as many dimensions as there are directions. An SVD gives
   the directions `Q`, a least-squares fit their strengths `K`. In the 16 matrices stored in BF16, 3 directions explain more than 99% of what changed
   within them. In the 37 MXFP8 ones the fit misses 4 to 14%, mostly rounding.
2. Within a layer, all matrices turned out to share the same 3 directions (overlap 0.99 to 1.00), so one set a layer is enough.
3. Each layer's directions are written as one control vector entry.

Nothing was trained, and no weight was requantized. To run it yourself (about 30 seconds on a CPU, Python with numpy, no GPU):

```bash
python3 extract.py --basalt path/to/basalt \
  Mistral-5-Nano-Preview-MXFP4.basalt NemoChonk-Nano-95B-A7B-Heretic-MXFP4.basalt heretic-cvec.gguf --edit heretic-edit.gguf
```

The packs are [jesdga's](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) and [L3Digital's](https://huggingface.co/L3Digital/NemoChonk-Nano-95B-A7B-Heretic-Basalt).
`--edit` also writes the exact edit as an adapter: closer to Heretic, a little slower (216 tok/s with one chat). A new run gives a file with other bytes but the same effect (difference below 1e-6).
The script should work for other edits of this model that change the same kinds of matrices. It stops if anything else changed.

## Credits and license

- [Mistral AI](https://huggingface.co/mistralai): the model
- [synthetic0x](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic): the Heretic edit this vector was taken from. The research behind it is theirs
- [p-e-w](https://github.com/p-e-w/heretic): Heretic, the method
- [L3Digital](https://huggingface.co/L3Digital/NemoChonk-Nano-95B-A7B-Heretic-Basalt): the Basalt pack of the edit
- [jesdga95](https://github.com/jesdga95/basalt): Basalt

The control vector is derived from the model and is under the [Mistral 5 Ecosystem Open-Weight License](LICENSE-MODEL.md), like the model and the edit.
`extract.py` is under the [MIT License](LICENSE).
