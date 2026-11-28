FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime

ARG DIFFUSERS_REV=ffd566461df1ab130c46bee8b0131469bcc756ed
ENV PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN git init /opt/diffusers && git -C /opt/diffusers fetch --depth 1 https://github.com/huggingface/diffusers.git "${DIFFUSERS_REV}" && git -C /opt/diffusers checkout --detach FETCH_HEAD \
    && python -m pip install /opt/diffusers runpod pillow 'torchvision==0.24.1' 'transformers==5.24.0' \
        'peft>=0.17' 'accelerate>=1.10' 'torchao==0.15.0' datasets bitsandbytes tensorboard sentencepiece ftfy
WORKDIR /app
COPY handler.py models.json train_options.py ./
RUN python -c "from diffusers import Flux2KleinPipeline, StableDiffusionXLPipeline, StableDiffusionPipeline; from torchao.float8 import Float8LinearConfig; import handler" \
    && for name in train_dreambooth_lora_flux2_klein.py train_dreambooth_lora_sdxl.py train_dreambooth_lora.py; do python "/opt/diffusers/examples/dreambooth/${name}" --help >/dev/null || exit 1; done
CMD ["python", "-u", "handler.py"]

