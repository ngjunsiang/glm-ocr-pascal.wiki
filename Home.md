# GLM-OCR on legacy Pascal GPUs

Run [GLM-OCR](https://github.com/zai-org/GLM-OCR) through [Ollama](https://ollama.com) with the
vision encoder on a legacy NVIDIA Pascal GPU (sm_61: GTX 10-series, MX150/2xx — 2 GB VRAM class)
and the small 0.5 B decoder on the CPU. End-to-end page OCR drops from minutes to under two
minutes; the encoder itself is ~4× faster than CPU.

**Everything you need to run it is in the repo
[README](https://github.com/ngjunsiang/glm-ocr-pascal#readme).** This wiki holds the background:
why the approach works on old cards, and the evidence behind the numbers.

## At a glance (measured, cold page)

| Setup | Encode | End-to-end |
|---|---|---|
| Ollama, CPU-only | ~240 s (~12 tok/s) | 300–470 s |
| **Ollama, encoder on MX150** | **53.6 s (53 tok/s)** | **76 s** |
| llama.cpp Vulkan (fallback) | ~134 s | ~656 s |

## In this wiki

- **[Feasibility Study](Feasibility-Study)** — why legacy Pascal still works: the driver/CUDA
  support matrix (580xx legacy branch, CUDA 13 dropping sm_61), the 2 GB VRAM budget math,
  runtime options compared (Ollama CUDA vs llama.cpp Vulkan), and the measured evidence.

## In the repo

- **[README](https://github.com/ngjunsiang/glm-ocr-pascal#readme)** — requirements, driver setup,
  model pull, the load-bearing Ollama environment, troubleshooting
- **`glmocr` CLI** — one-shot OCR: `glmocr page.png [prompt]`, served by a local Ollama
- **[Issue tracker](https://github.com/ngjunsiang/glm-ocr-pascal/issues)** — problems and
  improvements, especially from other sm_61 cards
