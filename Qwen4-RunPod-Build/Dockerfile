# syntax=docker/dockerfile:1
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS build
ARG LLAMA_REV=72a780e6a6b5e64aee96379f67765760003d7948
ARG CUDA_ARCH=86;120
ARG JOBS=2
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    git ca-certificates cmake ninja-build build-essential libssl-dev libcurl4-openssl-dev python3
WORKDIR /src
RUN git init && git fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_REV" && git checkout --detach FETCH_HEAD
# The CI runner has no GPU driver. Resolve libcuda.so.1 only while linking.
RUN mkdir /driver-stub && cp /usr/local/cuda/lib64/stubs/libcuda.so /driver-stub/libcuda.so.1 \
    && nm -D /driver-stub/libcuda.so.1 | grep -w cuMemMap
RUN cmake -DCMAKE_EXE_LINKER_FLAGS=-Wl,-rpath-link,/driver-stub -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON \
    && cmake --build build --target llama-server -j "$JOBS" \
    && mkdir /out && cp -a build/bin/. /out/ && cp LICENSE /out/LICENSE-llama.cpp

FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv python3-pip ca-certificates curl tini ffmpeg libgomp1 libcurl4 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
# Keep the chat front end on CPU. llama.cpp owns GPU memory.
RUN python3 -m venv /opt/web && /opt/web/bin/pip install --upgrade pip \
    && /opt/web/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision torchaudio \
    && /opt/web/bin/pip install open-webui==0.14.3 && /opt/web/bin/pip check \
    && /opt/web/bin/pip freeze > /opt/web-packages.txt
RUN python3 -m venv /opt/lab && /opt/lab/bin/pip install jupyterlab==4.7.0 openpyxl python-docx pypdf pandas pillow \
    && /opt/lab/bin/pip check && /opt/lab/bin/pip freeze > /opt/lab-packages.txt
WORKDIR /opt/workstation
COPY start.py ./
RUN python3 start.py --manifest && python3 -m py_compile start.py
COPY --from=build /out/ /opt/llama/
ENV LD_LIBRARY_PATH=/opt/llama:${LD_LIBRARY_PATH}
RUN --mount=type=bind,from=build,source=/driver-stub,target=/driver-stub \
    /opt/lab/bin/jupyter-lab --version && /opt/web/bin/open-webui --help >/dev/null \
    && LD_LIBRARY_PATH="/driver-stub:$LD_LIBRARY_PATH" /opt/llama/llama-server --help > /tmp/options 2>&1 && grep -q -- '--mmproj' /tmp/options
EXPOSE 3000 8888
ENTRYPOINT ["/usr/bin/tini","-g","--"]
CMD ["python3","/opt/workstation/start.py"]
