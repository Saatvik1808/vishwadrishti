# CLAUDE.md — Project Vishwadrishti

> *"Vishwadrishti"* (विश्वदृष्टि) — "world-vision." The project's working name.
> Codebase name: `vishwadrishti`
> Sister project to `vishwakarma` (Ramanujan IFC pipeline). Same naming family.

---

## 0. What this file is

This file is the **single source of truth** for the project. It is read by Claude (and Claude Code) at the start of every session, and by Saatvik whenever he forgets what he was doing.

If something contradicts this file, this file wins. If this file is wrong, update *this file first*, then change the code.

Last updated: see git log.

---

## 1. The one-sentence problem

> **How do we send the meaning of what a camera sees to a language model, using as little data as possible, fast enough to feel real-time, while keeping enough fidelity that the LLM can still answer useful questions about it?**

Hardware is explicitly **out of scope for now**. No ESP32. No phone. No BLE. No battery. We are solving the *algorithmic* problem in pure software, on a laptop, with simulated streams from video files.

Once we have a working software pipeline that beats the "just send JPEGs" baseline by a clear margin on a real benchmark, *then* we worry about putting it on hardware.

---

## 2. The Feynman version (read this when lost)

Three ways to describe a movie to a friend:

1. **Send the whole movie file** — accurate, huge, slow. (Today's OpenGlass: send JPEG.)
2. **Describe every scene in English words** — smaller, lossy, English is slow. (Today's Claude vision API: caption the image.)
3. **Invent a secret shorthand** — `42` = "man in red shirt", `891` = "coffee shop". You and your friend agree the codebook beforehand. Now `[42, 891, 12]` describes a scene in 3 numbers. (What we're building.)

The "shorthand inventor" is called a **tokenizer**. The "friend who understands the shorthand" is a **language model**. We train them together so they speak the same secret language.

Target: describe a frame in **16–32 codes** instead of **30,000 bytes of JPEG**. Roughly **300× compression** while preserving enough meaning to answer questions.

---

## 3. What success looks like

A single plot.

X-axis: **bytes transmitted per second** (log scale, from ~100 B/s to ~50 KB/s).
Y-axis: **accuracy on a real egocentric video QA benchmark** (Ego4D-NLQ or QaEgo4Dv2).

Three curves:

- **Baseline A:** Stream JPEG frames at varying quality/FPS → answer with frozen Qwen2.5-VL-7B.
- **Baseline B:** Stream pre-trained off-the-shelf tokens (NVIDIA Cosmos Tokenizer) → same LM.
- **Ours:** Stream tokens from our custom tokenizer → same LM.

**Project succeeds** if "Ours" lies clearly *above and to the left of* both baselines — i.e. higher accuracy at lower bitrate — across at least one order of magnitude of bitrate.

**Project fails / pivots** if at the same bitrate, JPEG beats us on Ego4D-QA. That means custom tokenization adds no value over commodity compression for this task, and we should pivot (see § 13).

This plot is the deliverable. Everything else is in service of it.

---

## 4. The five things to learn first (before writing any custom code)

Saatvik needs ~6 weeks of background before the custom-tokenizer phase makes sense. Do not skip this. Each item maps to one of the project's pillars.

| Pillar | What to learn | Best resource (free) |
|---|---|---|
| Neural net basics | Backprop, CNNs, Transformers (intuition only) | 3Blue1Brown NN series + Karpathy "Zero to Hero" videos 1–2 |
| How AI sees images | Patches → embeddings → meaning | "Illustrated Transformer" (Jay Alammar); Yannic Kilcher's ViT video |
| Tokenization & quantization | VQ-VAE, FSQ, what a "codebook" is | Aleksa Gordić's VQ-VAE YouTube; FSQ paper intro only |
| Vision-Language Models | How an LM consumes image tokens | Any "LLaVA explained" video; play with HuggingFace SmolVLM2 demo |
| Streaming attention | Why long video breaks transformers, attention sinks | StreamingLLM paper figure 1 + abstract |

Skip for now: Mamba/SSMs, the math notation in any paper, anything past month 6 of the original roadmap.

---

## 5. The architecture (software-only, no hardware)

```
┌──────────────────────┐
│ Input: video file    │  Pretend this is a stream from glasses.
│ (e.g. Ego4D clip)    │  We control fps, resolution, quality.
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│ Frame sampler        │  Decide which frames to encode.
│ (smart sampling)     │  In v1, naive: every Nth frame.
└──────────┬───────────┘  Later: learned importance.
           │
           ▼
┌──────────────────────┐
│ TOKENIZER            │  ← The thing we're actually building.
│ image → N tokens     │  Inputs:  224x224 or 384x384 RGB
│ (N ≈ 8–64)           │  Outputs: N integer codes from a fixed vocab
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│ Channel simulator    │  Adds latency, packet loss, bandwidth cap.
│ (in v0: passthrough) │  In v0 just write to a file/socket.
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│ Token buffer         │  Sliding window of last K frames' tokens.
│ + attention sinks    │  StreamingLLM-style: keep first few forever.
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│ DOWNSTREAM LM        │  In v1: frozen Qwen2.5-VL-7B (cloud).
│ tokens + text → text │  Later: small fine-tuned LM that natively
│                      │  speaks our codebook.
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│ Answer / caption     │
└──────────────────────┘
```

Five distinct modules. Each is a separate Python package. Each is independently testable.

---

## 6. Project layout

```
vishwadrishti/
├── CLAUDE.md                  ← this file
├── README.md                  ← public-facing, copy from §1 + §2
├── pyproject.toml
├── .python-version            ← 3.11
├── configs/                   ← all hyperparams via Hydra/OmegaConf
│   ├── data/
│   ├── tokenizer/
│   ├── train/
│   └── eval/
├── data/
│   ├── raw/                   ← Ego4D, COCO, downloaded once, gitignored
│   ├── processed/             ← frame extracts, gitignored
│   └── README.md              ← how to re-download everything
├── src/vishwadrishti/
│   ├── samplers/              ← frame sampling strategies
│   ├── tokenizer/             ← the heart of the project
│   │   ├── baselines/         ← JPEG, Cosmos wrapper
│   │   ├── fsq/               ← our FSQ implementation
│   │   └── titok/             ← our TiTok-style 1D tokenizer
│   ├── channel/               ← stream simulation
│   ├── consumer/              ← LM wrapper + streaming buffer
│   ├── eval/                  ← THE plot from §3, plus ablations
│   └── utils/
├── notebooks/                 ← exploration only, never imported
├── scripts/                   ← train.py, eval.py, the_plot.py
├── tests/                     ← pytest, must pass before any commit
└── runs/                      ← wandb logs, checkpoints, gitignored
```

---

## 7. The phases (software-only)

Each phase has a single deliverable. Do not move to phase N+1 until phase N's deliverable exists, is committed, and is reproducible from a clean clone.

### Phase 0 — Setup & baseline (2 weeks)
- Python 3.11, PyTorch 2.x, uv for env, ruff for lint, pytest for tests.
- `wandb` for experiment tracking (free tier).
- Download Ego4D narration QA subset (start with 100 clips, ~30s each). The full dataset is ~5 TB; we only need a small slice.
- Implement **Baseline A**: extract frames from a clip, save as JPEGs at varying quality, feed to Qwen2.5-VL via API, log bytes-vs-accuracy.
- Implement **Baseline B**: load NVIDIA Cosmos Tokenizer (`nvidia/Cosmos-0.1-Tokenizer-DI8x8` or similar), encode the same frames, save the integer tokens, write a tiny decoder/projector that lets Qwen2.5-VL consume them. (For v0, the simplest thing is: decode Cosmos tokens back to image, then send to Qwen. That's cheating a little but isolates the tokenizer from the LM consumption problem.)
- **Deliverable**: `python scripts/the_plot.py --baselines-only` produces a real plot of bytes-vs-accuracy with two curves on 100 Ego4D clips.

**Exit criterion**: the plot exists. The bug bar is low; numbers don't have to be impressive. We just need the measurement infrastructure to work end-to-end.

### Phase 1 — Train a tiny tokenizer on COCO (3 weeks)
- Clone `lucidrains/vector-quantize-pytorch`. Get the FSQ example running locally on CPU first.
- Write our own minimal FSQ tokenizer: a small CNN encoder (~5M params, ConvNeXt-Tiny or MobileNetV3 backbone) → 16 tokens of FSQ with levels `[8,8,8,5,5,5]` → small CNN decoder.
- Train on COCO 256×256 reconstruction with FSQ for ~24 hours on a rented 4090 (Vast.ai, ~$10).
- Evaluate reconstruction FID. Should land in the 10–30 range; perfect numbers are not the point yet.
- **Deliverable**: a `Tokenizer` class with `.encode(image) -> List[int]` and `.decode(tokens) -> image`. Reconstruction is visually OK.

### Phase 2 — Plug our tokenizer into the eval pipeline (1 week)
- Hook the Phase-1 tokenizer into the Phase-0 plot script as a third curve "Ours-v0".
- It will probably lose to Cosmos. That's fine. We need to *see* it lose to know what to fix.
- **Deliverable**: three curves on the same plot. Honest write-up of where Ours-v0 falls short.

### Phase 3 — Make it egocentric (4 weeks)
- Fine-tune Phase-1 tokenizer on Ego4D frames (not COCO). Add the **task loss**: encode → tokens → tiny frozen language model → predict the Ego4D narration. Train tokenizer + a small linear projector to maximize narration log-likelihood. This is the LLaVA-style trick that makes tokens "speak the LM's language."
- Add **temporal coherence regularizer**: when consecutive frames are visually similar (DINOv2 cosine > 0.9), penalize their tokens for differing too much. Encourages stable codes on static backgrounds.
- Re-run the plot. Ours-v1 should now beat Cosmos at low bitrates on Ego4D-QA. (If it doesn't: see § 13.)
- **Deliverable**: Ours-v1 curve, ideally above Cosmos at <500 B/frame.

### Phase 4 — Make it adaptive (4 weeks)
- Add **ElasticTok-style tail-drop training**: at train time, randomly truncate the token sequence to a variable length (4, 8, 16, 32, 64). The model learns to put the most important info at the front. At inference, we can spend more tokens on busy scenes and fewer on static ones.
- Implement a simple "budget controller" in the channel simulator: given a bandwidth cap, pick the right token count per frame.
- **Deliverable**: Ours-v2 that dominates the previous version *especially* under tight bandwidth constraints.

### Phase 5 — Make it streaming (4 weeks)
- Replace per-frame answering with a streaming LM: accumulate tokens over time, use **StreamingLLM-style attention sinks** (keep the first few tokens forever, slide a window over the rest).
- Evaluate on multi-question, time-grounded Ego4D-NLQ tasks: "What did I pick up 30 seconds ago?"
- **Deliverable**: a demo where you can ask questions about a 5-minute video as it streams, and the answers are consistent across time.

### Phase 6 — Write it up (4 weeks)
- Clean code, reproducibility checklist, model weights on HF Hub.
- Blog post + arXiv preprint. Decide later whether to submit to MobiCom / MLSys / NeurIPS workshop.

**Total: ~22 weeks of focused part-time work** (assumes ~10–15 hrs/week). 6 months. Stretches to 9–12 with life.

---

## 8. Tech stack (locked decisions)

- **Language:** Python 3.11.
- **DL framework:** PyTorch 2.x. (Not JAX. Not TF.)
- **Tokenizer ref:** `lucidrains/vector-quantize-pytorch` for FSQ; `bytedance/1d-tokenizer` for TiTok inspiration.
- **LM consumer (default):** Qwen2.5-VL-7B via API for evaluation. SmolVLM2-500M locally for fast iteration.
- **Data:** Ego4D narration subset + COCO. Both have permissive research licenses.
- **Compute:** local MacBook for dev; Vast.ai / RunPod for training. Hard ceiling: $200/month until Phase 3, then revisit.
- **Tracking:** Weights & Biases free tier.
- **Config:** Hydra. Every experiment has a config file in `configs/`; no hardcoded hyperparameters in code.

**Hard rules:**
1. No global state. Every module is a class or pure function.
2. Every model checkpoint is paired with the exact config that produced it.
3. No notebook code is imported into `src/`. Notebooks are exploratory only.
4. Every PR runs `pytest`, `ruff check`, `ruff format`. Failures block merge.

---

## 9. Things explicitly out of scope (do not touch)

This is a list of tempting rabbit holes that have killed similar indie projects. **Do not enter them in v1.**

- ❌ ESP32 / hardware / firmware. Nothing physical until Phase 6 is done.
- ❌ Custom CUDA kernels, FlashAttention surgery, kernel fusion.
- ❌ Multi-GPU training. One GPU until forced otherwise.
- ❌ Pretraining a language model from scratch. We always use someone else's frozen LM.
- ❌ Image generation, video generation, world models. We do *understanding*, not generation.
- ❌ Audio modality. Vision only.
- ❌ More than one tokenizer architecture per phase. Pick one, run it, learn, then pick the next.
- ❌ Mamba/SSM/RWKV. Only consider after Phase 5 if vanilla streaming attention breaks down.
- ❌ Building a UI. CLI scripts + Jupyter plots are enough until Phase 6.

If a new shiny idea appears mid-phase, write it down in `IDEAS.md` and *keep going*. The graveyard of indie research projects is paved with mid-phase pivots.

---

## 10. How to use Claude / Claude Code on this project

- **Always start a session by referencing this file.** "Read CLAUDE.md, then …"
- For any work that touches the tokenizer training loop, paste the relevant config + the specific failure mode. Don't ask "make the tokenizer better."
- For exploratory questions ("does FSQ make sense here?"), use the regular Claude chat, not Claude Code.
- For coding tasks, prefer narrow asks: "implement the FSQ quantizer module in `src/vishwadrishti/tokenizer/fsq/quantize.py` matching the API in `tokenizer/base.py`."
- When something works, write a regression test before moving on. Claude is good at writing pytest tests; ask it to.

---

## 11. Definitions (so we don't argue about words)

- **Token**: an integer from a fixed vocabulary. In our case the vocab size is determined by the FSQ levels — `[8,8,8,5,5,5]` gives 8×8×8×5×5×5 = 24,000-entry vocab.
- **Tokenizer**: the neural network that turns an image into N tokens. We train this. It has an encoder, a quantizer, and (for training) a decoder.
- **Codebook**: the lookup table from token-id → embedding vector. For FSQ this is implicit and never collapses; for VQ-VAE it is explicit and tricky.
- **Downstream LM**: the language model that consumes the tokens and produces text answers. We treat this as a near-frozen black box.
- **Bitrate**: bits-per-second of data sent through the simulated channel. Our main x-axis.
- **Task accuracy**: top-1 accuracy or BLEU/CIDEr on a downstream benchmark. Our main y-axis.
- **Phase**: a numbered milestone in §7. Each phase has exactly one deliverable.

---

## 12. The first week, concretely

Day-by-day, to break inertia:

- **Day 1:** Create the repo. `uv init`. Push to GitHub (private). Copy §1 + §2 into `README.md`. Commit this `CLAUDE.md`.
- **Day 2:** Set up `pyproject.toml`, ruff, pytest, pre-commit. Make a `hello_world` test that imports torch and prints CUDA availability. Push.
- **Day 3:** Sign up for Ego4D, accept license, download the smallest available subset (just narration annotations + a handful of clips). Document the steps in `data/README.md`.
- **Day 4:** Write a frame extractor: video file → folder of JPEGs at given FPS. Test on one clip.
- **Day 5:** Get a Qwen2.5-VL or Gemini Flash API key. Write a tiny client. Send one frame, get a caption. Measure latency.
- **Day 6–7:** Write the first version of `eval/the_plot.py` with **one** baseline curve (JPEG-at-various-quality). It will be ugly. That's fine.

End of week 1: you have a real-but-tiny working pipeline and a plot with one curve. That's the foundation.

---

## 13. When to pivot (kill criteria)

These are signals that the current plan isn't going to work and we should change course rather than push harder.

- **End of Phase 2:** if "Ours-v0" is worse than JPEG at *every* bitrate, the tokenizer architecture is wrong. Don't blame data; switch to a TiTok-style 1D tokenizer instead of CNN-grid.
- **End of Phase 3:** if even the egocentric-fine-tuned tokenizer can't beat NVIDIA Cosmos at any bitrate, the contribution isn't in the tokenizer. Pivot to **streaming + sampling**: keep Cosmos tokens, contribute the smart-sampler + streaming consumer. Still publishable, still useful, less ambitious.
- **End of Phase 4:** if adaptive bitrate gives <20% improvement, drop ElasticTok and ship Phase 3.
- **Any time:** if a paper drops that does exactly what we're doing, *read it carefully*. Either build on top of their open-source code (great — saves us months) or find what they didn't do (also great — clearer contribution).
- **Always:** if a phase takes >2× its planned time and isn't visibly close to done, stop and re-scope. Don't grind.

---

## 14. Why this matters (read when motivation is low)

Smart glasses are going to be the next platform. Meta, Apple, and Google all know it. The bottleneck won't be the optics or the chip — it'll be the *bandwidth and battery cost of streaming what you see to an AI*. Today's approach (send raw JPEGs to GPT-4V) is so wasteful that always-on AI glasses are physically impossible on a wearable battery.

Whoever figures out **semantic streaming compression for wearables** will own a piece of every smart-glasses stack built in the next decade. Apple's FastVLM, NVIDIA's Cosmos, and Meta's Perception Encoder are all attacking pieces of this. Nobody has glued the pieces together end-to-end for egocentric ambient capture under a tight bandwidth budget.

We can. Indie scale is fine for this. We don't need data scale; we need *taste* — picking the right benchmarks, the right baselines, the right tokenizer recipe.

This is a 6-month bet on a real research direction with a real-world payoff. Worst case, Saatvik becomes one of the few engineers in India fluent in modern multimodal-LLM systems. Best case, we have a paper, a patent, and the seed of a product.

---

## 15. Open questions (living list — answer as we go)

- Should the tokenizer share vocabulary with the downstream LM's text vocab (Chameleon/Liquid-style) or stay separate with a projector (LLaVA-style)? **Tentative answer:** separate + projector for v1; revisit at Phase 3.
- COCO pretraining first, then Ego4D fine-tune? Or Ego4D from scratch? **Tentative:** COCO first; egocentric data is too noisy to learn fundamentals on.
- What's the right benchmark for "accuracy"? Ego4D-NLQ accuracy? QaEgo4Dv2 BLEU? Custom? **Tentative:** start with QaEgo4Dv2-style multi-choice for cleanliness, add NLQ in Phase 5.
- When (if ever) do we fine-tune the downstream LM? **Tentative:** never in v1. Frozen Qwen2.5-VL all the way. Fine-tune only if we hit a clear ceiling.
- Is FSQ definitely better than VQ for our case? **Tentative:** yes for simplicity and codebook utilization; revisit only if FSQ underperforms.

Move answers from "tentative" to "decided" and update §8 when each becomes locked.

---

*End of CLAUDE.md. Everything in this file is editable. Edit it whenever reality drifts from the plan — but only after a phase deliverable, never mid-phase.*
