# Qwen4 AI Workstation · RunPod build kit

**Experimental Linux amd64 image for one trusted pod owner.** This repository contains the build recipe. A successful GitHub Actions run with publishing enabled produces the registry image. No model weights, credentials or personal files are included.

## Build once from a browser

1. Create a GitHub repository named `qwen4-ai-workstation`. Start private while testing. Extract the ZIP. Upload the contents, including Dockerfile, start.py, test_start.py and .dockerignore, at the repository root. Do not upload the ZIP itself.
2. Check that **.github/workflows/build.yml** exists on the default branch. If your file picker hides dot folders, use **Add file → Create new file**, type that full path and paste the contents of the identical top-level **workflow-copy.txt**. Commit. The copy is only for browser setup.
3. Open **Actions → Build workstation → Run workflow**. The default run only builds and tests, then discards the image. To keep the image, tick **publish** before starting. This pushes to GitHub Container Registry using the built-in workflow token. No Docker Hub login or local Docker install is needed. Check your GitHub Actions minutes and storage budget first. The CUDA build can take significant time and disk space.
4. After a successful push, copy the exact image tag from the run summary. It looks like `ghcr.io/owner/qwen4-ai-workstation:sha-0123456789ab`. Use your real tag. Authorize RunPod to pull the private package using registry credentials, or make the package public after review. Package and repository visibility are separate.
5. Create a **new private test template** with the settings below. Keep the working template until the replacement passes the acceptance checks. For public distribution review the upstream redistribution terms and retain required notices and branding. Publish the template only after testing with fresh credentials.

The workflow is manual. Rebuilding with the same Git commit can replace its tag if dependencies change. Pin the registry digest after validating a build. Python dependency inventories are stored in /opt/web-packages.txt and /opt/lab-packages.txt. Top-level app versions are pinned, transitive packages and Ubuntu packages can change.

## RunPod configuration

| Field | Starting value |
|---|---|
| Container image | Exact tag from the successful workflow |
| Container start command | **Leave completely blank** so the image CMD runs |
| GPU | One NVIDIA A40 48 GB or RTX PRO 4500 Blackwell 32 GB for testing |
| Container disk | 50 GB suggested |
| Persistent mount | 100–150 GB at /workspace, with about 50 GB free for a fresh model download |
| HTTP ports | 3000 Open WebUI and 8888 JupyterLab |
| TCP, UDP, 8080 | Leave closed. llama.cpp listens on loopback only. |

Delete the old QWEN_BOOT, encoded start command and LLAMA_ARG_MMPROJ variables from this new template. The image handles vision directly. Do not embed personal credentials in an image or public template. Configure these for each private deployment using [RunPod Secrets](https://docs.runpod.io/pods/templates/secrets). No terminal commands are required.

| Variable | Purpose |
|---|---|
| LAB_TOKEN | Unique random JupyterLab login token, 16+ characters |
| WEBUI_ADMIN_EMAIL | Your own email for a new WebUI database |
| WEBUI_ADMIN_PASSWORD | Unique WebUI bootstrap password, 16+ characters |
| WEBUI_SECRET_KEY | Separate random signing key, preferably 32+ characters. Keep stable on the same volume. |
| CTX_SIZE | 16384 by default. Set 32768 if tested with sufficient memory. |
| GPU_LAYERS | auto. CPU offload needs spare system RAM. |
| VISION | 1 by default. Set 0 for text-only diagnostics. |
| VISION_GPU | 0 places the projector on CPU. Set 1 to try GPU vision with spare VRAM. |

Use three distinct secrets. Public signup is disabled. Existing databases retain their previous admin login. This is a single-owner environment. JupyterLab provides root-level code execution in the container. Never share the token or mount an untrusted volume. Do not run multiple pods against one writable database. Back up /workspace/open-webui before upgrades. Prefer a volume with working SQLite locking and rename support. Global volume compatibility remains unverified.

## What happens on deployment

The image contains llama.cpp, Open WebUI, JupyterLab, and notebook libraries. On first launch, the host pulls the image. JupyterLab starts first. The launcher downloads the two Q5_K_M shards, Repair LoRA and F16 vision projector from the [pinned AtomicChat revision](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/tree/49f35b4c7e2180028143ce868754e005f9912439). File sizes and SHA-256 values come from a manifest built into the image. Existing matching files are reused. The first check of older downloads may read about 44 GB. Later boots trust verification markers when size and modification time match. If a file differs, use JupyterLab to move it aside before restarting. Preserve old files until you confirm you have backups.

The launcher starts llama.cpp, checks its authenticated /v1/models response, then starts Open WebUI. Expect initial database setup and possible auxiliary model downloads by Open WebUI. Watch Container Logs for **Ready: chat 3000, files 8888**. An image pull, loading weights into memory and allocating context still take time. No runtime apt, pip, git clone or CUDA compilation is in the launcher.

- Open **Connect → 3000** for chat. Test a short text prompt in a fresh chat without tools, then attach a small image and ask about a visible detail. If needed, enable vision for the model in Open WebUI.
- Open **Connect → 8888** for JupyterLab. Save exports to /workspace/files and notebooks to /workspace/notebooks. Chat replies do not automatically create files.
- Model files live at /workspace/models/qwen4. Chat data lives at /workspace/open-webui. Reuse the same persistent volume. Replacing a volume changes which files the pod sees.

## Acceptance checks before sharing

1. Run a clean build and deploy on the target GPU. Confirm both logins reject unauthenticated access and both services work with the owner's credentials.
2. Verify text generation, an image prompt and a notebook export. Watch VRAM and host RAM. A 32 GB card may need CPU offload. No GPU profile is certified yet.
3. Recreate the pod with the same volume. Confirm chats and exports persist, logs show Reusing for all four files and there is no compiler output. Test changing CTX_SIZE.
4. If startup fails after JupyterLab starts, it stays available for recovery when possible. GPU billing continues. Stop the pod if idle. Check Container Logs for the first exception before retrying.
5. Build failures on small runners may require a larger runner or a single CUDA architecture. The default build targets SM 86 and 120. Change CUDA_ARCH in Dockerfile to 86 for A40 only or 120 for Blackwell workstation only. Do not set native on a CPU-only build runner.

## Components

[llama.cpp revision](https://github.com/ggml-org/llama.cpp/commit/72a780e6a6b5e64aee96379f67765760003d7948) · [Open WebUI](https://github.com/open-webui/open-webui) · [JupyterLab](https://github.com/jupyterlab/jupyterlab) · [NVIDIA CUDA](https://hub.docker.com/r/nvidia/cuda) · [RunPod templates](https://docs.runpod.io/pods/templates/manage-templates)

The model publisher labels this variant uncensored. Review generated content before acting on it. Upstream licenses apply to each component.
