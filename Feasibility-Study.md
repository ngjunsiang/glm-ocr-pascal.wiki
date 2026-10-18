# Feasibility study — GLM-OCR on legacy Pascal via Ollama

> Back to [Home].

> **Setup guide:** see the repo [README](https://github.com/ngjunsiang/glm-ocr-pascal#readme). This page is the behind-the-scenes feasibility record: driver/CUDA support matrix, VRAM budget math, runtime options and measured evidence.

# Feasibility: quantized GLM-OCR on this laptop's MX150

*Investigated 2026-10-18 (scheduled task). Machine: Xiaomi Mi Notebook Pro, Arch Linux, kernel 7.2.9-arch1-1, 15 GB RAM. The machine-independent setup guide lives in the repo [README](https://github.com/ngjunsiang/glm-ocr-pascal#readme).*

## Verdict

**Conditional-feasible.** The hardware supports it (Pascal sm_61 is the *last-generation-capable* legacy platform — it runs, but on borrowed time), the model variants can be made to fit 2 GB VRAM, and the projected win is **3–5× per page** (encode 35–57 s → ~3–6 s). But three gates stand between here and there, and all three need **root** — nothing further could be smoke-tested from this user account:

1. **The NVIDIA drivers are deliberately disabled on this machine.** `/etc/modprobe.d/disable-nvidia.conf` blacklists `nvidia` *and* `nouveau` (with `nouveau modeset=0`). Undoing this is a user decision — it was presumably done for Optimus battery/heat reasons, and re-enabling the dGPU costs idle power.
2. **The driver that supports the MX150 no longer exists in the main Arch repos.** `[nvidia]` currently ships **615.78.08**, and the 580 series is the *last* branch supporting Pascal; on Arch this means the AUR legacy package (`nvidia-580xx-dkms` + utils) built against a very new kernel (7.2.9) — DKMS patch risk is real but typically carried by the AUR maintainer.
3. **The compute runtime must still target sm_61.** CUDA 13 removed Maxwell/Pascal/Volta entirely; **CUDA 12.9 was the last toolkit supporting them**. Ollama's bundled CUDA build in recent releases is CUDA-13-era and may no longer carry sm_61 binaries — the fallback is a self-built llama.cpp (CUDA 12.9, `-DCMAKE_CUDA_ARCHITECTURES=61`) or llama.cpp's Vulkan backend on the proprietary driver (Vulkan 1.3 works fine on Pascal with the 580 driver).

Because of all three, **no GPU smoke test could be run** (vulkaninfo shows only the Intel UHD 620; the MX150 is invisible to every compute stack until a kernel driver is bound — see evidence below).

## 1. Hardware audit (evidence)

```
$ lspci -k | grep -A3 -i nvidia
01:00.0 3D controller: NVIDIA Corporation GP108M [GeForce MX150] (rev a1)
    Subsystem: Xiaomi Mi Notebook Pro [GeForce MX150]
    Kernel modules: nouveau          ← available in-tree, NOT loaded
$ lsmod | grep -E '^(nvidia|nouveau)' ; (empty — no driver bound)
```

```
$ cat /etc/modprobe.d/disable-nvidia.conf
blacklist nvidia
blacklist nvidia_drm
blacklist nvidia_modeset
blacklist nvidia_uvm
blacklist nouveau
options nouveau modeset=0          ← deliberate, machine-wide disable
```

```
$ bootctl status → Firmware UEFI 2.50 (INSYDE Corp.), Secure Boot: disabled
                   ← good: no out-of-tree module signing hurdle
$ sudo -n true   → "a password is required"  ← no root for the automation
$ vulkaninfo --summary → Devices: GPU0 = Intel UHD 620 (KBL GT2), Mesa 26.2.4
                   ← no NVK device: impossible without nouveau loaded
```

Mesa 26.2.4 and vulkan-icd-loader are installed; user is in the `bumblebee` group (historic Optimus setup). The MX150 drives no display (iGPU does), so its 2 GB VRAM has effectively no display reserve.

## 2. CUDA / driver compatibility for Pascal (MX150 = GP108, sm_61) — verified current facts

| Component | Status for sm_61 (as of Oct 2026) |
|---|---|
| NVIDIA driver | **580 series is the last branch supporting Maxwell/Pascal/Volta** (NVIDIA confirmed via Phoronix 2025-07-01); maintained as 580.xx Legacy with critical fixes into 2026. Current Arch `nvidia` = 615.78.08 → **does not support MX150**. |
| Arch packages | Mainline `nvidia`/`nvidia-open` unusable (`nvidia-open` is Turing+ only). Need AUR: `nvidia-580xx-dkms` + `nvidia-580xx-utils` + `linux-headers` (7.2.9.arch1-1 in repo). DKMS-vs-new-kernel build breakage is the main install risk. |
| CUDA toolkit | **CUDA 13.0 (Aug 2025) removed Maxwell/Pascal/Volta** (nvcc cannot target them; libraries dropped). CUDA 12.8/12.9: deprecated but still functional — **12.9 is the last usable toolkit**. Arch's `cuda` repo package is 13.x → need NVIDIA's CUDA 12.9 runfile or an archived AUR package. |
| PyTorch-ecosystem note | Maxwell/Pascal were dropped from CUDA-12.8-era wheels (2025-07) — consistent picture: the ecosystem is closing. |
| Vulkan | Proprietary 580 driver exposes Vulkan 1.3 on Pascal (fine for llama.cpp Vulkan). NVK (mesa nouveau) exists for Pascal in Mesa 26.2.4 but requires nouveau *loaded with modeset=1* — directly contradicted by this machine's config. |

Sources: [Phoronix – NVIDIA 580 Linux Driver Is The Last For Maxwell/Pascal/Volta](https://www.phoronix.com/news/NVIDIA-580-Linux-Driver-Last-HW), [TechPowerUp – NVIDIA's v580 Driver Branch Ends Support for Maxwell, Pascal and Volta](https://www.techpowerup.com/338497/nvidias-v580-driver-branch-ends-support-for-maxwell-pascal-and-volta-gpus), [NVIDIA official support plan for Maxwell/Pascal/Volta](https://nvidia.custhelp.com/app/answers/detail/a_id/5706/), [CUDA 13 drops Maxwell/Pascal coverage](https://www.reddit.com/r/hardware/comments/1kewuub/cuda_toolkit_deprecates_support_for_maxwell).

## 3. VRAM budget (2 GB GP108, no display reserve)

| Component | Size | Fits in 2 GB? |
|---|---|---|
| glm-ocr LLM q8_0 (891 M) | ≈ 0.95 GB | ✅ with ~0.15 GB KV (q8_0 @ 16 k) + runtime overhead → ~1.25 GB resident |
| CLIP projector fp16 (434 M) | ≈ 0.87 GB + encode activations (1024-token batches) ≈ 1.0–1.2 GB peak | ⚠️ alone yes, together with the q8_0 LLM → ~2.3 GB = **over budget** |
| LLM locally re-quantized to q4 | ≈ 0.55 GB | ✅ both fit: ~0.55 + ~1.1 = ~1.7 GB, tight but workable |

Split-offload notes: ollama splits automatically by layer; llama.cpp gives explicit control (`-nglp`, `-ot` / `--override-tensor` to pin `\.ffn_.*_exps\.`-style tensors — for this model, pin the *mmproj* to GPU instead). The high-value target is the **vision encoder**: it dominates CPU per-page cost (35–57 s of the ~65–470 s/page). Encoding is compute-bound and the MX150's 384 Pascal cores should cut it to single-digit seconds; LLM generation (0.5 B) gains less (~2×).

## 4. Runtime options, ranked by effort

| # | Path | Effort | Notes |
|---|---|---|---|
| a | Driver (AUR 580xx) + **existing Ollama** | low | Ollama auto-probes CUDA at startup. **Risk:** recent Ollama builds are CUDA-13-era; if their bundled llama.cpp lacks sm_61 cubins/PTX, GPU discovery fails ("no compatible GPU"). Diagnose from `serve.log` after install. |
| b | **llama.cpp self-built** CUDA 12.9 + `-DCMAKE_CUDA_ARCHITECTURES=61`, driving the existing GGUF blobs (`~/.ollama/models/blobs/`, incl. the mmproj file) with an OpenAI-compatible `llama-server` | medium | Most reliable CUDA path; needs CUDA 12.9 toolchain (Arch repo ships 13.x → NVIDIA 12.9 runfile). ~30–60 min build on this CPU. |
| c | **llama.cpp Vulkan build** + proprietary 580 driver's Vulkan | medium | Avoids the CUDA-version trap entirely (Vulkan 1.3 on Pascal is solid); encode speed usually between CPU and CUDA. |
| d | NVK (nouveau) — no driver install, only un-blacklist + `modeset=1` | low effort, high risk | Experimental on Pascal legacy (non-GSP) nouveau; performance immature; also contradicts this machine's deliberate power configuration. Only worth trying if (a)–(c) are rejected. |

**Smoke test status: blocked.** All four paths require a kernel driver bound (sudo + reboot for (a)–(c); config edits for (d)). Vulkan today enumerates only the Intel iGPU, so nothing GPU-side could be measured. CPU baseline for comparison when a test becomes possible: encode 35–57 s/page, generation 2–16 tok/s (q8_0, 16 k ctx), ~65–470 s/page end-to-end depending on load.

## 5. What's needed to make it work (copy-pasteable, user-run)

```bash
# 0) Decide: this re-activates the dGPU you disabled for battery/heat reasons.
# 1) Un-blacklist the NVIDIA stack (remove or comment out the whole file)
sudo mv /etc/modprobe.d/disable-nvidia.conf /etc/modprobe.d/disable-nvidia.conf.bak

# 2) Install the last Pascal-capable driver (AUR legacy 580) + headers
#    (using an AUR helper of your choice; building against kernel 7.2.9 is the risky step)
paru -S nvidia-580xx-dkms nvidia-580xx-utils linux-headers
sudo dkms status            # confirm the module built for 7.2.9-arch1-1

# 3) Reboot, then verify
nvidia-smi                  # should list the MX150
vulkaninfo --summary        # GPU1: NVIDIA, Vulkan 1.3 (only with 580xx-utils installed)

# 4a) Cheapest first test: restart Ollama (same env as now) — it auto-detects CUDA.
#     Watch serve.log: either GPU layers offload, or "no compatible GPU" → path (b)/(c).
ollama serve                            # with the usual OLLAMA_* env (see README)

# 4b) If Ollama's CUDA build lacks sm_61: build llama.cpp against CUDA 12.9
#     (NVIDIA 12.9 runfile — Arch's cuda package is 13.x, which dropped sm_61)
git clone https://github.com/ggml-org/llama.cpp
# (clone location arbitrary; commands below assume the llama.cpp checkout as cwd)
cmake -S . -B build \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DGGML_VULKAN=OFF
cmake --build build --config Release -j4
# then serve the existing blobs, or use the Vulkan backend instead:
cmake -S ... -B ... -DGGML_VULKAN=ON   # alternative if CUDA arch support fights back

# 5) Measure: encode s + tok/s on one 150 DPI page vs the CPU baseline
```

**Rollback** = restore the blacklist file and reboot (the dGPU returns to its fully powered-down state).
