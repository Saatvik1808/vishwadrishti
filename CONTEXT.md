# R&D Roadmap: Semantic Visual Tokens for Smart-Glasses → LLM Streaming

**TL;DR**
- The single most defensible, ambitious-but-tractable path is **not** to run a neural tokenizer on the ESP32-S3 itself — it's to redefine the problem as **task-aware, temporally-redundant-aware semantic compression where the encoder lives on the phone (Apple Neural Engine / Hexagon NPU)** and the ESP32-S3 acts as a learned-frame-importance gate plus low-bitrate camera. Concretely: the ESP32 ships JPEGs (or small learned features) only when a tiny on-board "novelty/importance" classifier fires; the phone runs a distilled MobileCLIP/FastViT-class encoder that emits **temporally-coherent, ElasticTok-style variable-length token streams** consumed by a streaming VLM with attention sinks. This is shippable AND publishable.
- The fully-on-glasses VQ-tokenizer concept as originally framed is **infeasible on ESP32-S3** for any modern semantic codebook — 512KB SRAM / 8MB PSRAM and 240MHz LX7 cores realistically support only ≤1–2 MB INT8 CNNs at sub-1 FPS for vision; even MobileCLIP-S0 (~50M params) does not fit. The ESP32 is the wrong layer for "semantic" tokenization. Use it for *gating*, not encoding.
- Realistic budget: **~$3–8k of cloud GPU** (RunPod community H100 ≈ $1.99/hr or Vast.ai ≈ $1.49–1.87/hr in 2025–26 markets) over 12–18 months gets you a publishable result at MobiCom/SenSys/MLSys level. The original "stream VQ tokens from glasses" framing has been partially explored (Cosmos, MAGVIT-v2, TiTok, ElasticTok) but **temporal-redundancy-aware, bandwidth-budget-aware, end-to-end-trained streaming for egocentric VLM ingestion** is genuinely open and an indie can contribute meaningfully there.

---

## Key Findings

### 1. The State of the Art is consolidating fast around three layers
Modern semantic-token pipelines decompose into: **(a) a tokenizer** (continuous or discrete; VQ-VAE → VQGAN → MAGVIT-v2's LFQ → FSQ → BSQ → TiTok 1D → Cosmos / ElasticTok), **(b) a connector** to an LLM (linear, MLP, Q-Former, perceiver, or codebook-share with vocabulary expansion à la Chameleon/Liquid), **(c) a streaming-aware LLM front-end** (StreamingLLM attention sinks, sliding window with KV-cache reuse, Mamba/SSM, VideoLLM-online's FIFO frame queue, StreamingVLM 2025).

Headline numbers worth memorizing:
- **TiTok**: 32 tokens for a 256² ImageNet image with 1.97 gFID — 64× fewer tokens than a 2D VQGAN grid.
- **Cosmos Tokenizer (NVIDIA, Jan 2025)**: 8×16×16 spatio-temporal compression, 12× faster than prior SOTA, available as discrete-video (DV8x16x16) and continuous-video (CV8x8x8); commercially-usable Open Model License.
- **MAGVIT-v2 / LFQ**: 2¹⁸ codebook (≈262k entries) with no embedding lookup — codebook collapse no longer the bottleneck.
- **FSQ (Mentzer 2023, ICLR 2024)**: replace VQ with per-dim rounding to small integer sets (typically d<10, L=5–8) — ≈100% codebook utilization, no commitment loss, no auxiliary losses; *the right default for an indie*.
- **FastVLM (Apple, CVPR 2025)**: FastViTHD hybrid encoder gives 85× faster TTFT than LLaVA-OneVision at 1152² with 0.5B LLM; 3.4× smaller vision encoder. Already runs on iPhone.
- **SmolVLM2 (HF, 2025)**: 256M / 500M / 2.2B variants; 500M-Video uses 1.8 GB GPU RAM for video inference; built on SigLIP + SmolLM2.
- **ElasticTok (Berkeley/DeepMind, ICLR 2025)**: tail-drop training yields *adaptive* token counts per frame — 3.5× and 5× efficiency boosts on image and video respectively at fixed reconstruction quality.
- **LongVU (Meta, 2024)**: average **2 tokens per frame** at 1 FPS for hour-long video by combining DINOv2-similarity frame pruning + cross-modal query-conditioned spatial pooling.
- **FastV (ECCV 2024 Oral)**: drop ~50% of vision tokens after layer 2 of the LLM; 45% FLOPs reduction, near-zero accuracy loss. Companion methods: VTW, VisionZip, ToMe, LLaVA-PruMerge, V²Drop.
- **StreamingLLM (Xiao/Han, ICLR 2024)**: keep KV of first ~4 "sink" tokens + recent window → infinite-length stable inference, 22.2× speedup over recompute. Generalized to vision in **StreamingVLM (arXiv 2510.09608, Oct 2025)** and **VideoLLM-online (CVPR 2024)** — the two papers most directly adjacent to your problem.
- **MobileCLIP / MobileCLIP2 (Apple)**: 50M total params, ~3 ms image+text latency on iPhone 12 Pro Max — this is the *realistic* "small encoder" budget. **TinyVLM (arXiv 2603.00136)** pushes further: 285 KB RAM, 892 KB flash, 26 FPS on STM32H7 via Matryoshka distillation — closest published prior art to your "ESP32 tokenizer" idea, and it deliberately does *only zero-shot detection*, not LLM-grade semantic tokens.

### 2. What's actually novel vs. what big labs have done
- **Done by big labs (don't redo)**: generic visual tokenization quality (Cosmos, MAGVIT-v2), generic mobile CLIP/VLM (Apple FastVLM, MobileCLIP2, Meta Perception Encoder April 2025 + EUPE 2026), egocentric video datasets (Ego4D, Ego-Exo4D, Aria Gen 2 Pilot Dataset), generic streaming-VLM (StreamingVLM, VideoLLM-online), Ray-Ban Meta's production stack (offload to phone + cloud).
- **Genuinely open and tractable for an indie** (this is where to plant your flag):
  1. **Joint optimization of (frame-importance gate on MCU) + (variable-length tokenizer on phone) + (streaming-VLM consumer) under a hard bandwidth budget.** No published end-to-end work treats *all three layers* as one differentiable system optimized for egocentric, hour-long ambient capture.
  2. **Temporal coherence of discrete codes across frames**, especially under motion blur, lighting jitter, and the frequent micro-saccade-like camera moves of head-mounted cameras. Cosmos and ElasticTok address temporal compression for *generation*, not for downstream LLM reasoning over long horizons.
  3. **Bandwidth-rate-distortion-task curves at <1 kbps** for egocentric VLM tasks — the "<0.3 bpp VLM benchmark" literature (arXiv 2512.20901) is brand new and undersaturated.
  4. **Codebook sharing with a target LLM's tokenizer** for egocentric streams (Liquid/Chameleon do this for general images at training scale you can't match, but nobody has done it for an *Ego4D-narration-aligned* small LM).
  5. **Predictive-coding-style "transmit only the residual"**: send tokens only when a tiny world model on the phone is *surprised*. No published wearable-AI system does this with modern tokenizers.
- **Patentable** vs commodified: the tokenizer architectures themselves are commodity; what is patentable is (a) the gating-policy + adaptive-bitrate co-training, (b) specific codebook-LLM-tokenizer alignment recipes for streaming wearable use, (c) energy-aware scheduling between glasses/phone/cloud.

### 3. The hardware reality check is brutal but clarifying
- **ESP32-S3**: dual LX7 @ 240 MHz, 512 KB SRAM, 8 MB PSRAM (slow vs SRAM), ESP-NN gives ~7.2× speedup on int8 conv. Realistic capability: MobileNetV2 at 8-bit runs at sub-1 FPS at 96×96; published TinyVLM-style models hit ~26 FPS on STM32H7 (a faster Cortex-M7) only because the model is 892 KB and the task is *zero-shot tagging*, not "produce LLM-compatible semantic tokens." A useful 50M-param semantic encoder will not fit.
- **BLE 5.0** on ESP32-S3 maxes out at ~1–2 Mbps real throughput (often 200–500 kbps reliably). **Wi-Fi** can do 10+ Mbps but burns ≈300–500 mW vs. ~30 mW for BLE — battery-killing for a ~250 mAh wearable cell. This is the actual bandwidth budget that should drive the entire research framing: **a useful system targets ~50–500 kbps over BLE**, which means ~5–50 frames of 1k-bit tokens per second OR ~1–10 KB JPEG per second.
- **Phone is the real compute target**: iPhone 15+ Neural Engine (~17 TOPS) and Snapdragon 8 Gen 3 Hexagon (~45 TOPS) easily run FastVLM-0.5B and SmolVLM2-256M in real time. This is where a learned tokenizer should live.
- **What to add**: nothing exotic. Keep ESP32-S3. Optionally add a **Himax WiseEye2 (HX6538)** or **Sony IMX500** intelligent sensor as a comparison platform for a paper. Do not pivot to Snapdragon dev kits unless you abandon the indie/cheap-glasses thesis.

---

## Details

### A. Recommended technical architecture (the "best path" claim)

**Three-tier system, jointly trained:**

```
ESP32-S3 glasses              Phone (iPhone/Android)            Cloud (optional)
┌──────────────────┐          ┌─────────────────────────┐       ┌──────────────┐
│ OV2640 → ISP     │   BLE/   │ Distilled tokenizer     │ Wi-Fi │ Qwen2.5-VL   │
│ Tiny gate net    │  Wi-Fi   │ (FastViTHD / MobileCLIP │ when  │ or GPT-class │
│ (≤200 KB INT8,   │  ≈100    │ -derived, ≈10–30 M par) │ uncert│ for hard Q's │
│  fires on        │  kbps    │                         │       │              │
│  novelty)        │ ────►    │ ElasticTok-style adaptiv│       │              │
│ Sends JPEG OR    │          │ VQ/FSQ → 8–64 tokens/   │       │              │
│ pre-encoded      │          │ frame                   │       │              │
│ feature          │          │                         │       │              │
│                  │          │ Streaming small LM      │       │              │
│                  │          │ (SmolLM2-360M/SmolVLM2) │       │              │
│                  │          │ + StreamingLLM sinks +  │       │              │
│                  │          │ sliding window          │       │              │
└──────────────────┘          └─────────────────────────┘       └──────────────┘
```

**Why this is the right factoring:**
- The ESP32 carries **only** the cheapest possible decision: "is this frame worth transmitting?" That's a 50–200 KB MobileNet-tiny binary classifier trained against frame-novelty labels (DINOv2 cosine similarity threshold, head-IMU stillness, OCR-text-presence). Easy to ship, big battery win.
- The phone carries the actual semantic encoder — this is the only layer where running a real 10–30 M-param ViT/hybrid encoder is realistic, and where **iOS Core ML / Android NNAPI / MLC-LLM** infrastructure already exists.
- The downstream LM is small enough (256M–2B) to run on-phone for short queries, with cloud Qwen2.5-VL fallback for hard reasoning.

**Tokenizer design choice (opinionated):**
- Use **FSQ** rather than VQ — no codebook-collapse babysitting, ~100% utilization out of the box, simple to optimize. Typical config: `levels=[8,8,8,5,5,5]` → 64 K codebook, `d=6`.
- Encoder backbone: distilled **FastViTHD** (Apple) or a **MobileCLIP-S2 image tower** (50M, 3 ms on iPhone 12 Pro Max), then a **TiTok-style** learnable register-token bottleneck to **N adaptive tokens** per frame (N ∈ {4, 8, 16, 32, 64}).
- Adaptive count via **ElasticTok tail-drop training** so the system can tune tokens-per-frame at inference based on a phone-side budget.
- Codebook either *separate from LLM vocab with a learned linear projector* (LLaVA-style, simpler to train) or *interleaved into LLM vocab* (Chameleon/Liquid-style, requires LM continued pretraining ≈ 50–200 B tokens, expensive — skip unless paper-scope demands it).

**Streaming consumption:**
- Treat each frame's tokens as one "chunk." Keep first chunk's tokens permanently as **attention sinks** (StreamingLLM). Maintain a **sliding window of last ~K tokens** (K ≈ 2k–8k). **VideoLLM-online's FIFO + parallelized encoder/LLM scheme** is the right inference template.

### B. Concrete 12–24 month roadmap

**Months 1–2 — Literature replication and baselining (~$300 GPU)**
- Read the priority-5 list (next section).
- Train a vanilla **VQ-VAE on COCO 256²** end-to-end, then **FSQ on the same**, then **TiTok on ImageNet-256** at 32 tokens. Confirm reconstruction FID matches papers within 10%. Use `lucidrains/vector-quantize-pytorch` and `bytedance/1d-tokenizer` (TiTok) repos — both clean PyTorch.
- Set up `OpenGlass` end-to-end on a XIAO ESP32-S3 Sense + iPhone, get JPEG→GPT-4V baseline working. This is your strawman.
- Compute: 1× RTX 4090 on Vast.ai @ ~$0.30–0.40/hr for ~300 hours = $100–150. Or RunPod community H100 @ $1.99/hr for ~50 hours = $100.
- **Success metric**: reproduce TiTok within 10% of paper FID; OpenGlass works on your hardware; you can articulate exactly which 2 papers in the SOTA you intend to differentiate from.
- **Failure mode**: if you can't reproduce TiTok in 6 weeks, the project is too ambitious — pivot to a smaller scope (e.g., frame-importance gating only).

**Months 3–6 — Custom tokenizer for egocentric stream (~$1.5–2.5k GPU)**
- Train an **egocentric-specialized FSQ tokenizer** on a 50–200 hour subset of **Ego4D** + **Ego-Exo4D**, conditioned on a downstream task signal: caption-prediction (LLaVA-style: feed tokens + question to a frozen SmolLM2-360M, train tokenizer + projector to maximize answer log-likelihood on Ego4D narration QA pairs).
- Start with **continuous tokens** (skip quantization) to confirm the pipeline works, then turn on FSQ. Target **8–32 tokens/frame**.
- Implement **ElasticTok tail-drop**: random-length masking of the token sequence at train time so the model learns to allocate tokens by complexity.
- Add a **temporal-coherence regularizer**: L1 between adjacent-frame token embeddings in static-camera segments (detect via IMU or DINOv2 sim), encouraging codes to *not* flicker on background regions.
- Compute: 1–2 weeks on 4× A100 80GB or 2× H100. RunPod/Lambda 4×A100 ≈ $4–6/hr × 200 hr = $800–1200. Add another $500–1000 for ablations.
- **Success metric**: at 16 tokens/frame, downstream Ego4D-NLQ or QaEgo4Dv2 accuracy within 90% of the same SmolVLM2 fed full 64-token-per-frame SigLIP features.
- **Failure mode**: discrete tokenization gap >20% on egocentric tasks. Fallback: ship a *continuous*-token (FP16, 32-d, 8 tokens/frame = 512 B/frame) version — that's *still* a valuable indie contribution.

**Months 6–9 — Distill to phone form factor (~$1–1.5k GPU)**
- Distill the encoder from FastViTHD-class (≈40M) down to a MobileCLIP-S0/S1 sized student (≈25M) using **multi-modal reinforced training (MobileCLIP recipe)** combined with task loss from your downstream SmolVLM. Convert to Core ML (`coremltools`) for iPhone and to NNAPI/MLC-LLM for Android.
- Build the iOS demo app (Apple ships a FastVLM iOS sample app — fork it). Wire BLE GATT camera ingest from XIAO ESP32-S3 → on-phone encoder → on-phone SmolVLM2-500M.
- **Success metric**: <100 ms phone-side per-frame tokenization at 256² on iPhone 14+; full pipeline from ESP32 capture → answer ≤ 1.5 s.

**Months 9–12 — Hardware integration + frame-importance gate on ESP32 (~$300 GPU)**
- Train a **tiny binary "transmit?" classifier** on the ESP32: 96×96 input, MobileNetV2-α0.35-style or smaller, INT8, ~150 KB. Labels = "this frame contains content not seen in last 5 s with cosine-sim < 0.85 in a teacher DINOv2 small" + "frame is sharp" + "IMU not in saccade". Use ESP-DL / TFLite Micro.
- Real-world testing: walk around with the glasses for hours; measure (a) bandwidth saved, (b) downstream VLM task quality vs. always-on, (c) battery life.
- **Success metric**: 5–10× bandwidth reduction with <5% downstream task degradation; >2× battery life vs. always-on JPEG streaming.

**Months 12–18 — Temporal/streaming extensions, optimization (~$1.5–2k GPU)**
- Integrate **StreamingVLM-style attention-sink + sliding window** training of a streaming SmolVLM that consumes your token stream over hour-long videos. Use the **Inf-Streams-Eval / LongVideoBench / OVOBench-Realtime** benchmarks.
- Optional: **predictive-coding residual transmission** — train a tiny phone-side world model that predicts next-frame tokens; ESP32 transmits only when prediction-error exceeds threshold. This is the most novel single sub-contribution.
- Investigate **Mamba/SSM** consumer in place of transformer LM for true linear-time streaming (VideoMamba, Vamba, MoMa as starting points).

**Months 18–24 — Paper, patent, possible product**
- Target one A-tier venue. Best fits in priority order: **MobiCom** (full systems venue, loves wearable-AI bandwidth-efficiency papers; strong fit), **SenSys**, **MLSys**, **UbiComp/IMWUT**, **NeurIPS/ICCV systems track**, **CVPR efficient-VLM workshop**.
- File a provisional patent on the joint gate+tokenizer+codebook training recipe + adaptive bandwidth scheduler before public release — costs ~$150 USPTO fee for a provisional, 12-month protection.
- Open-source the models under Apache 2.0 (or NVIDIA-style Open Model License), keep the *training data curation pipeline* and *deployment app* private if commercializing.

**Total cloud GPU budget estimate: $4.5–8 k over 24 months.** Provider choice (mid-2025 to early-2026 prices):
- **Best price/availability for an indie**: **Vast.ai** for sweep/exploration runs ($1.49–2.00/hr H100, marketplace), **RunPod community cloud** for reliable training runs ($1.99/hr H100, $0.30–0.40/hr 4090), **Lambda Labs on-demand** ($2.49–2.99/hr H100) when you need stability. Avoid AWS/GCP/Azure unless you already have credits.
- **Hardware**: keep MacBook Pro, XIAO ESP32-S3 Sense (~$15) ×3, Seeed Vision AI Module V2 (Cortex-M55+Ethos-U55, ~$25) as Himax-class comparison, OV5640 module for 5MP comparison, lithium polymer cells, your 3D printer for housings. Optional: a 24 GB RTX 4090 workstation for ~$2k saves cloud cost long-term.

### C. Five papers to read first (priority order)
1. **Mentzer et al., "Finite Scalar Quantization: VQ-VAE Made Simple"** (ICLR 2024, arXiv 2309.15505) — your default tokenizer, eliminates 90% of VQ pain.
2. **Yan et al., "ElasticTok: Adaptive Tokenization for Image and Video"** (ICLR 2025, arXiv 2410.08368) — variable-length tokens are the right abstraction for bandwidth-constrained streams.
3. **Xiao et al., "Efficient Streaming Language Models with Attention Sinks"** (ICLR 2024, arXiv 2309.17453) — the inference-time framing for ambient capture.
4. **Chen et al., "VideoLLM-online: Online Video LLM for Streaming Video"** (CVPR 2024, arXiv 2406.11816) — closest published end-to-end streaming-VLM system; your engineering template.
5. **Vasu et al., "FastVLM: Efficient Vision Encoding for Vision Language Models"** (CVPR 2025, arXiv 2412.13303) + **MobileCLIP / MobileCLIP2** (arXiv 2311.17049 / 2508.20691) — the actual feasible mobile encoder family.

Honorable mentions: **MAGVIT-v2** (ICLR 2024) for LFQ; **Cosmos Tokenizer** paper (arXiv 2501.03575) for video tokenization SOTA + open weights; **LongVU** (arXiv 2410.17434) for the "2 tokens per frame at 1 FPS" template; **TinyVLM** (arXiv 2603.00136) for the MCU-deployment realism check; **StreamingVLM** (arXiv 2510.09608) for the most current streaming-VLM training recipe; **EUPE** (Meta, 2026) for distillation recipes if you go that route.

### D. First repos to fork
- `lucidrains/vector-quantize-pytorch` — clean PyTorch reference for VQ, FSQ, LFQ, BSQ; *start here*.
- `bytedance/1d-tokenizer` — TiTok official.
- `LargeWorldModel/ElasticTok` — Apache 2.0, run as-is on your COCO/Ego4D pipeline.
- `apple/ml-fastvlm` and `apple/ml-mobileclip` — for the encoder side.
- `huggingface/smollm` (vision/finetuning notebook) — for the SmolVLM2 finetuning loop.
- `mit-han-lab/streaming-llm` — to harvest the attention-sinks KV-cache code.
- `showlab/videollm-online` — closest streaming-VLM scaffold; fork directly.
- `BasedHardware/OpenGlass` — your hardware/firmware/UI starting point.
- `NVIDIA/Cosmos-Tokenizer` (now folded into `nvidia-cosmos/cosmos-predict1`) — to compare against and post-train on egocentric video.

### E. First experiment that gives a clean signal
Before writing any custom code, do this in **week 2**:

1. Take 100 random Ego4D 30-second clips, extract 1 FPS = 30 frames each.
2. For each clip, compute three token streams:
   - JPEG bytes (your strawman, ≈10 KB/frame at q=70).
   - **Cosmos-Tokenize1-DI8x8-360p discrete tokens** (~256 tokens/frame, ~16 bits each = 512 B/frame).
   - **Quick-trained FSQ at 16 tokens/frame** (you train this in 1 day on COCO).
3. For each, feed the decoded reconstruction (or the tokens directly via Liquid-style projector) to a frozen Qwen2.5-VL-7B and ask the Ego4D narration QA questions.
4. Plot **bytes-per-frame vs. answer accuracy.**

If your 16-token FSQ stream lies *above* the JPEG curve, the thesis works. If it lies *below* even Cosmos at the same bitrate, your custom tokenizer offers no advantage over an off-the-shelf one — pivot to **either** (a) the *frame-importance gate* angle alone, or (b) the *streaming-LLM-consumer* angle with off-the-shelf Cosmos tokens. Both are still publishable but less ambitious.

### F. Communities and venues
- **Discords/Slacks**: EleutherAI (#multimodal channel is active for tokenizer/VLM work), HuggingFace Discord (#computer-vision, #smol-models), Mojo / NVIDIA developer Discord for Cosmos. Based Hardware Discord (OpenGlass community — direct user feedback).
- **Subreddits**: r/MachineLearning (paper announcement), r/LocalLLaMA (deployment-focused, will help you with on-device inference), r/esp32 (firmware), r/AugmentedReality (form-factor and UX feedback).
- **Twitter/X to follow**: @SongHan_MIT (StreamingLLM/efficient inference), @lucidrains (vector-quantize-pytorch maintainer), @giffmana (Lucas Beyer, vision tokenization), @WilsonYan, @hao_ai_lab (LongVU/streaming), @AndresMarafioti (SmolVLM2), Apple ML team accounts. Yann LeCun's egocentric/world-model threads cite the relevant Aria/Ego4D work.
- **Conferences/venues to target** (priority order for your work): **MobiCom**, **SenSys**, **MLSys**, **UbiComp/IMWUT**, **NeurIPS Datasets & Benchmarks** (if you build a benchmark), **CVPR/ECCV efficient-VLM and egocentric workshops**, **ICCV** (handicrafted to your CV-strength), **ASPLOS** (if you push the systems angle).

### G. Alternative routes ranked

| Route | Novelty | Indie-feasibility | Downstream usefulness | HW feasibility | Time-to-demo |
|---|---|---|---|---|---|
| **Original "ESP32 emits VQ tokens"** | Medium — already partly explored by TinyVLM, Cosmos | **Low** — encoder won't fit on S3 | Medium | **Poor** | 6+ months and still likely not work |
| **Tokenizer on phone + ESP32 frame-gate (recommended)** | High at the *system* level | **High** | **High** | **Excellent** | 3–4 months to first working demo |
| Frame-importance learned classifier on ESP32 only | Low–Medium | **Very high** | Medium | Excellent | 4–6 weeks |
| Adaptive streaming based on local model uncertainty | High | High | High | Good (phone-side) | 2–3 months |
| Cross-modal RAG over personal video memory | Medium (well-explored in LLM-RAG) | High | High commercial | Good | 2–3 months |
| World-model / predictive-coding residual transmission | **Highest** — genuinely under-explored for wearables | Medium-Low (training instability) | Very high if it works | Good (phone-side world model) | 6–9 months to first signal |
| Event camera / DVS sensor approach | High but well-covered by neuromorphic community | Low — DVS sensors expensive ($300+ vs $5 for OV2640), small open-source ecosystem | High in niches (gaze) | Hardware swap required | 6+ months |
| Neural compression for ML downstream (Ballé-style + VLM benchmark) | Medium — papers like arXiv 2512.20901 just opened this | High | High | Excellent | 2–3 months |
| Slot-attention / object-centric tokens | High novelty, but training is finicky | Medium | Medium for VLM ingestion | Phone-side OK | 4–6 months |

**Best combo for the most ambitious viable path**: recommended-route + **predictive-coding residual transmission** as the headline novelty. It's a single coherent paper: "Predictive-coded variable-length semantic tokens for sub-1-kbps egocentric VLM streaming." That's a MobiCom-shaped story.

### H. What "good enough" looks like at each milestone
- Month 2: TiTok reproduction within 10% of paper rFID. OpenGlass→GPT-4V demo works. Plot of bytes-per-frame vs. Ego4D-QA accuracy with three baselines exists.
- Month 6: FSQ tokenizer at 16 tokens/frame achieves ≥90% of full-token VLM accuracy on Ego4D-NLQ.
- Month 9: On-phone (iPhone 14+) end-to-end latency from BLE-received JPEG to streamed VLM answer ≤ 1.5 s; tokenizer ≤ 100 ms.
- Month 12: ESP32-side frame gate yields ≥5× bandwidth reduction with <5% accuracy drop and ≥2× battery life vs. always-on baseline.
- Month 18: Hour-long streaming-VLM demo runs stably on phone (no KV-cache OOM, no quality degradation past 30 minutes).
- Month 24: Paper submitted, code released, ≥1 external user has the OpenGlass-fork running on their head.

---

## Recommendations

1. **Commit to the three-tier architecture, not the original ESP32-tokenizer plan.** This is the single highest-leverage change. The ESP32 *can* run a useful learned model, but only the gate, not the encoder. Re-frame the project's elevator pitch as: *"sub-1 kbps semantic streaming for egocentric AI via jointly-optimized gate + adaptive-rate tokenizer + streaming VLM."*

2. **Buy nothing new for hardware until Month 9.** XIAO ESP32-S3 Sense + iPhone + MacBook + cloud GPU is enough. Add a Seeed Grove Vision AI V2 (~$25) only when you want a Himax/Cortex-M55 comparison point for a paper.

3. **Use FSQ as the default quantizer, not VQ.** Save 1–2 months of codebook-collapse-debugging.

4. **Run the Section E "first experiment" in week 2.** It is a $50, 10-day go/no-go test. If JPEG beats your tokens at the same bitrate on Ego4D-QA, the central thesis is wrong and you should pivot to the gating-only or RAG-over-memory route immediately.

5. **Choose your venue early and write toward it.** MobiCom papers look very different from CVPR papers. The systems-paper framing (bandwidth, energy, latency) is *much* easier for an indie to nail than a pure ML novelty paper, because you can actually ship and measure the system. Pick MobiCom or SenSys.

6. **Use RunPod community + Vast.ai for compute.** Skip Lambda/CoreWeave/hyperscalers. Set a hard ceiling of **$500/month** on cloud GPU early, raising to $1k/month only for the major training runs in Months 3–6 and 12–18.

7. **Open-source aggressively but file a provisional patent first.** A $150 USPTO provisional gives you 12 months of cover; release code/weights two weeks after filing.

8. **Triggers that should change your plan:**
   - If by Month 4 your custom tokenizer can't beat Cosmos-DI8x8 on bandwidth-vs-accuracy → stop training tokenizers, switch to consuming Cosmos tokens and focus on the *streaming LM consumer* + *gate* contributions. Still publishable.
   - If by Month 9 the on-phone end-to-end latency exceeds 3 s → drop the on-phone LLM, keep tokenizer on phone, stream tokens to cloud Qwen2.5-VL. Reframe as "low-bandwidth cloud-VLM for wearables."
   - If by Month 12 battery life isn't >2× the OpenGlass baseline → the gate is the wrong abstraction; investigate event-camera/DVS instead, or accept the result (it's still a paper) and move on.
   - If a major lab publishes a strictly-superior end-to-end system (this is the largest existential risk; Meta/Apple/Google could ship this any time) → pivot to *personalization*: per-user, on-device fine-tuning of the tokenizer on the wearer's own ambient capture. That is harder for big labs to do because of privacy.

---

## Caveats

- The pace of this field is brutal. **StreamingVLM** appeared in October 2025, **EUPE** in early 2026, **Cosmos** in January 2025 — the SOTA snapshot in this report will partially decay over the project lifetime. Re-do the literature scan every 3 months and have a written list of "papers that would obsolete my contribution."
- Several key claims in this report rest on a small number of recent papers (e.g., StreamingVLM Oct 2025, EUPE 2026, Cosmos Jan 2025) which have not yet been independently replicated at indie scale. Treat their headline numbers as upper bounds, not floors.
- The cloud-GPU price quotes are mid-2025 to early-2026 market rates; spot/community pricing is volatile and could move ±50% in either direction. Always compare current Vast.ai live pricing before committing to a multi-day run.
- "Patentable" claims here are informal — actual patentability requires a search and prosecution by a patent attorney; provisional filing is cheap, but a full utility patent in the US is $5–15k all-in.
- ESP32-S3 inference numbers (TFLite Micro, ESP-NN benchmarks, ~7.2× int8 speedup, ~26 FPS for ~1 MB models on STM32H7) are from manufacturer/community benchmarks under favorable conditions; your real-world frame-rate will likely be 30–50% lower because of camera DMA, BLE radio contention, and PSRAM access overhead.
- The Ray-Ban Meta architecture description is from a third-party LLMOps writeup, not a Meta publication. Treat it as directionally correct but not authoritative.
- The "patentable vs commodified" line is a moving target — Apple, Meta, and NVIDIA are all filing aggressively in this exact space, and an indie's freedom-to-operate is not guaranteed even on novel-looking work. Doing your own freedom-to-operate search before commercializing is essential.
- Several Mamba/SSM-based streaming-video results cited above come from preprints (some 2025–2026) that have not yet had peer-reviewed venue acceptance; treat them as a research direction, not as established baselines.
- You will not match the data scale of Apple/Meta/Google. Do not try to. The right indie strategy is *narrow domain (egocentric), tight system constraints (sub-1 kbps), open-source distribution* — three axes where big labs do not have an unfair advantage.