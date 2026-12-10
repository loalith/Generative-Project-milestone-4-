# Text-to-Image Generation with Stable Diffusion: Embedding Baseline, Sampler Tuning and Evaluation

Course project (IE7615, Fall 2026, Northeastern University). Team: Gokul Chandar Kumaran, Loalith Madala, Yagna Praneeth Reddy Panguru.

We follow one pipeline, **Stable Diffusion 1.5 with its CLIP ViT-L/14 text encoder**, through four milestones. We measure how realistic the images are, how closely they follow the prompt, and what each setting costs in time.

- **Milestone 1:** a text-to-embedding baseline on 4,926 cleaned COCO 2017 validation image-caption pairs.
- **Milestone 2:** a hand-written CLIP -> U-Net (classifier-free guidance) -> VAE sampler, checked pixel by pixel against the Diffusers pipeline, and tuned for guidance, scheduler and step count.
- **Milestone 3:** an evaluation on 500 Flickr30k captions with FID, KID, Inception Score, two CLIP scorers, retrieval accuracy, paired significance tests, sweeps over guidance, steps and text embedding, and swap-test probes.
- **Milestone 4:** baseline-versus-improved comparison, galleries of successes and failures, a rehearsal on new prompts and a live demo.

The final report is in `report/`.

## Quick start: run the live demo in Google Colab

1. Open `notebooks/04_milestone4_eval_and_live_demo.ipynb` in Colab (`File > Upload notebook`).
2. Choose `Runtime > Change runtime type > T4 GPU`.
3. Run the cells from the top down to **Core functions** (config, setup and models). The first run downloads about 4 GB.
4. Go to **G. LIVE DEMO**, type a prompt, and press **Generate** (or Enter).

The demo can compare all configurations on the same seed or run a single one. **Best of N** makes N candidates in one batch and keeps the one with the best average CLIP score, which costs N times the time. Each result shows its CLIP-L and CLIP-B scores and its time in seconds, and about 5 s per image on a T4. You can also call `demo("a prompt")` directly in a cell, and `pd.concat(HISTORY)` lists everything generated so far.

## Repository layout

Adjust the names to match the repository.

```
.
├── README.md
├── notebooks/
│   ├── 01_text_to_embedding_baseline.ipynb          # Milestone 1
│   ├── 02_milestone2_sampler_and_tuning.ipynb       # Milestone 2
│   ├── 03_milestone3_evaluation.ipynb               # Milestone 3
│   └── 04_milestone4_eval_and_live_demo.ipynb       # evaluation + live demo (Colab)
├── results/
│   ├── tables/                                      # CSV tables written by the notebook
│   └── figures/                                     # figures used in the report
└── report/
    └── IEEE_Final_Report.pdf
```

## Running the evaluation notebook

Everything runs from `04_milestone4_eval_and_live_demo.ipynb`. The first cells install the packages (diffusers, transformers, accelerate, safetensors, ipywidgets, peft, torchmetrics, torch-fidelity, datasets, scipy) when run in Colab.

The notebook caches every generated image in `outputs_demo/`, keyed by its exact settings. A rerun only generates what is missing. Tables are saved to `outputs_demo/tables/` and figures to `outputs_demo/figures/`.

The **Config** cell has a `PROFILE` switch that sets the run size:

| Profile | Captions | Reference photos | Use it for |
|---|---|---|---|
| `express` | 12 | 40 | checking that the pipeline works (the numbers are not meaningful) |
| `quick` | 60 | 150 | a first look |
| `standard` | 200 | 500 | sweeps and tables |
| `report` | 500 | 1,000 | the full run behind the report |

At about 5 s per image on a T4, the 500-caption comparison alone is roughly two hours. Use `report` for any number you quote.

Sections of the notebook:

| Section | What it produces |
|---|---|
| A | FID, KID, Inception Score, CLIP-L and CLIP-B, speed, real-photo floor |
| A2 | retrieval accuracy (top-1 and top-5) |
| B | sweeps over guidance scale, steps and scheduler, and text embedding |
| C | swap-test probes (colour, counting, spatial, roles, text, style) |
| D | best and worst images, with written observations |
| E | baseline versus improved model, with significance tests |
| F | rehearsal on new prompts, with a human check |
| G | live demo |

To evaluate a fine-tuned checkpoint, set `FT_MODE` to `"unet"` or `"lora"` and `FT_PATH` in the Config cell. The results below use the pretrained weights (`FT_MODE = "none"`).

## Main results (500 Flickr30k captions, same prompts and seeds)

| Model | FID | KID x1000 | IS | CLIP-L | CLIP-B | s / image |
|---|---|---|---|---|---|---|
| SD 1.5 baseline (PNDM, 50 steps, CFG 7.5) | 101.9 | 8.7 ± 2.8 | 13.8 | 28.54 | 33.00 | 4.68 |
| SD 1.5 tuned (DPM++ 2M Karras, 30 steps, CFG 10) | 102.6 | 10.5 ± 3.1 | 13.0 | 28.81 | 33.20 | 2.73 |
| SD 2.1-base (same sampler settings) | 104.1 | 12.0 ± 3.0 | 12.5 | 28.33 | 33.59 | 3.24 |
| Real photos (held-out floor) | 92.6 | 0.1 ± 1.4 | 12.9 | 28.09 | 32.37 | - |

Findings:
- The tuned sampler is 1.7 times faster with no measurable loss of realism and a small but significant alignment gain (+0.26 CLIP-L, Wilcoxon p = 0.0014).
- Guidance above about 5 to 7.5 costs realism for almost no extra alignment.
- The way the text is embedded matters more than the model. A pooled sentence vector (FID 313) or a zero unconditional embedding (FID 208) breaks generation.
- The judge changes the ranking: CLIP-L prefers SD 1.5 and CLIP-B prefers SD 2.1, so a model should not be scored only by its own text-encoder family.
- Every model struggles with spatial relations, counting and rendered text. Automatic scores are lenient, so the notebook also shows the images and asks for a human rating.

## Limitations

- FID at N = 500 (200 for the sweeps) is biased upward, so gaps of a point or two are noise. We lean on KID and report the real-photo floor.
- CLIP-L is biased towards SD 1.5, and our visual inspection is qualitative.
- The swap test uses 8 to 12 images per category, so category differences between models are not significant.
- The Milestone 2 tuning used only ten prompts, on a different GPU.
- The `express`, `quick` and `standard` profiles use few prompts, so their FID, accuracy and p-values are for checking that the pipeline works, not for quoting.

## Ethical notes

Flickr30k and COCO contain photographs of real people, and their captions carry annotators' biases, which a model trained on similar web data can reproduce. Generated photorealistic images of people can mislead and should be labelled as generated. The notebook loads the pipeline with the safety checker disabled so that it does not blank images during evaluation; a deployed system should keep it enabled. Stable Diffusion models are released under OpenRAIL-type licenses that restrict harmful uses, and Flickr30k is for non-commercial research use. Do not redistribute the dataset images.

## References

Rombach et al., latent diffusion (CVPR 2022); Radford et al., CLIP (ICML 2021); Ho and Salimans, classifier-free guidance (2022); Heusel et al., FID (NeurIPS 2017); Bińkowski et al., KID (ICLR 2018); Hessel et al., CLIPScore (EMNLP 2021). The full list is in the report.
