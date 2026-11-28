"""RunPod worker for Synthtrain. Only signed R2 URLs carry datasets and artifacts."""
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from collections import deque
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from urllib.parse import urlsplit


MODELS = json.loads(Path(__file__).with_name("models.json").read_text(encoding="utf-8"))
TRAINERS = Path("/opt/diffusers/examples/dreambooth")
MAX_DATASET_BYTES = 4 * 1024**3
MAX_ADAPTER_BYTES = 256 * 1024**2


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


R2 = urllib.request.build_opener(NoRedirect)


def signed_r2_url(value):
    url = urlsplit(value)
    if (url.scheme != "https" or not url.hostname or not url.hostname.endswith(".r2.cloudflarestorage.com")
            or url.netloc != url.hostname or not url.query or url.fragment):
        raise ValueError("Ungültige R2-URL.")
    return value


def download(url, path, limit):
    size = 0
    with R2.open(signed_r2_url(url), timeout=60) as response, path.open("wb") as output:
        while block := response.read(1024 * 1024):
            size += len(block)
            if size > limit:
                raise ValueError("R2-Datei überschreitet das Größenlimit.")
            output.write(block)


def upload(url, path, content_type):
    with path.open("rb") as data:
        req = urllib.request.Request(
            signed_r2_url(url), data=data, method="PUT",
            headers={"Content-Length": str(path.stat().st_size), "Content-Type": content_type},
        )
        with R2.open(req, timeout=120) as response:
            response.read()


def unpack_images(archive, directory):
    directory.mkdir()
    with zipfile.ZipFile(archive) as package:
        members = package.infolist()
        if not 10 <= len(members) <= 5000:
            raise ValueError("Ein Trainingspaket braucht zwischen 10 und 5.000 Bildern.")
        total = 0
        seen = set()
        for member in members:
            if (not re.fullmatch(r"[0-9]{6}\.jpg", member.filename) or member.filename in seen
                    or not 0 < member.file_size <= 16 * 1024**2):
                raise ValueError("Das Trainingspaket enthält einen ungültigen Bildeintrag.")
            total += member.file_size
            if total > MAX_DATASET_BYTES:
                raise ValueError("Das entpackte Trainingspaket ist zu groß.")
            seen.add(member.filename)
            (directory / member.filename).write_bytes(package.read(member))
    return len(seen)


def train_command(model_id, model, directory, output, params):
    resolution = params["resolution"]
    steps = params["steps"]
    if type(steps) is not int or not 50 <= steps <= 10_000 or resolution not in model["resolutions"]:
        raise ValueError("Ungültige Trainingsschritte oder Auflösung.")
    prompt = params["prompt"]
    if not isinstance(prompt, str) or not 1 <= len(prompt) <= 1500:
        raise ValueError("Ungültige Trainingsbeschreibung.")
    command = [
        sys.executable, "-u", str(TRAINERS / model["script"]),
        "--pretrained_model_name_or_path=" + model["train_model"], "--instance_data_dir=" + str(directory),
        "--output_dir=" + str(output), "--instance_prompt=" + prompt, "--resolution=" + str(resolution),
        "--train_batch_size=1", "--gradient_checkpointing", "--mixed_precision=bf16",
        "--learning_rate=0.0001", "--lr_scheduler=constant", "--lr_warmup_steps=0", "--seed=42",
        "--max_train_steps=" + str(steps), "--checkpointing_steps=" + str(steps + 1), "--rank=16",
        "--use_8bit_adam", "--report_to=tensorboard", "--center_crop",
    ]
    if model_id == "flux2-klein-4b":
        command.extend(["--offload", "--do_fp8_training", "--cache_latents", "--guidance_scale=1",
                        "--use_aspect_ratio_buckets"])
    elif model_id == "sd15":
        command.append("--pre_compute_text_embeddings")
    return command


def train(inp, model_id, model, work, progress):
    archive = work / "dataset.zip"
    directory, output = work / "images", work / "adapter"
    progress(1, "Bilder aus R2 laden")
    download(inp["input_url"], archive, MAX_DATASET_BYTES)
    count = unpack_images(archive, directory)
    archive.unlink()
    progress(3, f"Basismodell und {count} Bilder vorbereiten")
    command = train_command(model_id, model, directory, output, inp)
    tail = deque(maxlen=12)
    last_report = -1
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace",
                          env={**os.environ, "TOKENIZERS_PARALLELISM": "false"}) as process:
        for line in process.stdout:
            text = line.strip()
            if text:
                tail.append(text[-320:])
            if "Steps" not in text:
                continue
            match = re.search(r"(\d+)\s*/\s*" + str(inp["steps"]) + r"\b", text)
            if match:
                step = int(match.group(1))
                percent = min(96, 4 + 92 * step // inp["steps"])
                if percent > last_report:
                    progress(percent, f"{step} / {inp['steps']} Trainingsschritte")
                    last_report = percent
        if process.wait():
            raise RuntimeError("Der LoRA-Trainer ist fehlgeschlagen. " + " ".join(tail)[-1400:])
    weights = output / "pytorch_lora_weights.safetensors"
    if not weights.is_file() or not 0 < weights.stat().st_size <= MAX_ADAPTER_BYTES:
        raise RuntimeError("Der Trainer hat keinen gültigen LoRA-Adapter erzeugt.")
    progress(97, "Adapter in R2 speichern")
    upload(inp["output_url"], weights, "application/octet-stream")
    return {"images": count, "bytes": weights.stat().st_size}


def generate(inp, model, work, progress):
    import diffusers
    import torch

    size, seed, prompt = inp["size"], inp["seed"], inp["prompt"]
    if (type(size) is not int or size not in model["resolutions"] or type(seed) is not int
            or not 0 <= seed < 2**32 or not isinstance(prompt, str) or not 1 <= len(prompt) <= 1500):
        raise ValueError("Ungültige Bildparameter.")
    progress(4, "LoRA-Adapter und Basismodell laden")
    weights = work / "adapter.safetensors"
    download(inp["input_url"], weights, MAX_ADAPTER_BYTES)
    pipeline = getattr(diffusers, model["pipeline"]).from_pretrained(model["generate_model"], torch_dtype=torch.bfloat16)
    pipeline.load_lora_weights(str(work), weight_name=weights.name)
    pipeline.enable_model_cpu_offload()
    pipeline.set_progress_bar_config(disable=True)
    steps = model["preview_steps"]

    def step_end(_pipeline, step, _timestep, callback_kwargs):
        progress(8 + (step + 1) * 86 // steps, f"Bild wird erstellt · Schritt {step + 1} von {steps}")
        return callback_kwargs

    result = pipeline(prompt=prompt, width=size, height=size, num_inference_steps=steps,
                      guidance_scale=model["guidance"], generator=torch.Generator().manual_seed(seed),
                      callback_on_step_end=step_end)
    if any(getattr(result, "nsfw_content_detected", None) or []):
        raise RuntimeError("Der Sicherheitsfilter des Basismodells hat die Ausgabe zurückgehalten.")
    path = work / "image.png"
    result.images[0].save(path, format="PNG")
    upload(inp["output_url"], path, "image/png")
    return {"seed": seed, "width": size, "height": size}


def handler(job):
    inp = job.get("input") or {}
    if inp.get("task") == "capabilities":
        yield {"synth_version": 1, "models": list(MODELS)}
        return
    model_id, task = inp.get("model"), inp.get("task")
    if model_id not in MODELS or task not in ("synth_train", "synth_generate"):
        raise ValueError("Dieses Synthtrain-Modell oder die Aufgabe wird nicht unterstützt.")
    updates = Queue()

    def progress(percent, phase):
        updates.put(("progress", {"percent": percent, "phase": phase}))

    def work():
        try:
            with tempfile.TemporaryDirectory(prefix="synthtrain-") as temp:
                if task == "synth_train":
                    result = train(inp, model_id, MODELS[model_id], Path(temp), progress)
                else:
                    result = generate(inp, MODELS[model_id], Path(temp), progress)
            updates.put(("result", result))
        except Exception as error:
            updates.put(("error", error))

    Thread(target=work, daemon=True).start()
    while True:
        try:
            kind, value = updates.get(timeout=10)
        except Empty:
            continue
        if kind == "error":
            raise value
        yield {kind: value}
        if kind == "result":
            return


if __name__ == "__main__":
    import runpod

    runpod.serverless.start({"handler": handler, "return_aggregate_stream": True})

