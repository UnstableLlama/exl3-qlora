# Soft prompts: quick how-to

A soft prompt is a system prompt made of trained vectors instead of words. The
model stays frozen. It suits style, persona and fixed behaviours, not new facts.

> Tested on CPU only so far. No GPU training run yet, so treat the learning rate
> and step count as starting points.

## 0. Before you start

exllamav3 does not work with `tokenizers` 1.0.0:

```bash
pip install "tokenizers<1"
```

If the model's architecture has not been trained here before, check it first:

```bash
python training/qlora_validate_native.py --model M
```

`M` is the EXL3 model directory throughout. It needs spare `<unusedN>` or
`<reservedN>` tokens in its tokenizer.

## 1. Make a dataset

One chat per line, in `cat.jsonl`:

```json
{"messages": [{"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "content": "Meow."}]}
```

Use varied questions, so the behaviour carries over to ones it has not seen.

## 2. Set up

```bash
python training/soft_prompt.py prepare --model M --out sp/cat --init-text "You are a cat. You only ever meow." --dataset cat.jsonl
```

`--init-text` should already ask for the behaviour. Each vector starts as one of
its tokens, so its length sets the number of vectors (or pass `--rows 16`).

This writes `sp/cat/train.yaml`. Edit `lr`, `steps` or `batch` there.

## 3. Train

```bash
python training/qlora_train.py --config sp/cat/train.yaml
```

## 4. Try it

```bash
python training/qlora_infer_native.py --model M --adapter sp/cat/adapter --prompt-format jinja --chat-template-file sp/cat/chat_template.jinja --template-vars '{"enable_thinking": false}' --prompts "How do I boil an egg?"
```

Leave out `--template-vars` if `train.yaml` has no `template_vars` line. For a
fair comparison, also run the model with your `--init-text` as an ordinary system
prompt. If that works just as well, you don't need the soft prompt.

## 5. Export and use it

Save the vectors as one small file (about 80 KB for 16 rows, 2560 wide):

```bash
python training/soft_prompt.py export --prep sp/cat --adapter sp/cat/adapter --out cat.safetensors
```

Then write them into a copy of the model. No requantize is needed, and the
original is not modified:

```bash
python training/soft_prompt.py bake --soft-prompt cat.safetensors --model M --out M-cat
```

Load `M-cat` like any other model, using its own chat template.

## If something is off

| Problem | Try |
|---|---|
| Works at first, then fades in long replies | `prepare --placement user`, which repeats the tokens in every user message. Models with sliding-window attention lose sight of the system prompt. |
| Only works with thinking off | Add rows with `reasoning_content` and `"template_vars": {"enable_thinking": true}`. |
| Loss is jumpy or replies turn to nonsense | Lower `lr`. |
| Loss barely moves | Raise `lr` (up to about 0.01) or `steps`, or use more rows. |
| GPU without bf16 (T4) | Add `compute_dtype: float16` and `attn_impl: eager` to `train.yaml`. |

More detail: [training/README.md](../training/README.md#soft-prompts-soft_promptpy).
