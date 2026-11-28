"""RunPod worker for Synthtrain. Only signed R2 URLs carry datasets and artifacts."""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from collections import deque
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from urllib.parse import urlsplit

if __package__:
    from .train_options import flux_target_modules, validate_train_options
else:
    from train_options import flux_target_modules, validate_train_options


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


def download(url, path, limit, report=None):
    size = 0
    with R2.open(signed_r2_url(url), timeout=60) as response, path.open("wb") as output:
        length = response.headers.get("Content-Length", "")
        total = int(length) if length.isdecimal() else None
        if total is not None and total > limit:
            raise ValueError("R2-Datei überschreitet das Größenlimit.")
        last = 0.0
        if report:
            report(0, total)
        while block := response.read(1024 * 1024):
            size += len(block)
            if size > limit:
                raise ValueError("R2-Datei überschreitet das Größenlimit.")
            output.write(block)
            now = time.monotonic()
            if report and now - last >= 2:
                report(size, total)
                last = now
        if report:
            report(size, total)


def upload(url, path, content_type):
    with path.open("rb") as data:
        req = urllib.request.Request(
            signed_r2_url(url), data=data, method="PUT",
            headers={"Content-Length": str(path.stat().st_size), "Content-Type": content_type},
        )
        with R2.open(req, timeout=120) as response:
            response.read()


def unpack_images(archive, directory, report=None):
    directory.mkdir()
    with zipfile.ZipFile(archive) as package:
        members = package.infolist()
        if not 10 <= len(members) <= 5000:
            raise ValueError("Ein Trainingspaket braucht zwischen 10 und 5.000 Bildern.")
        total = 0
        seen = set()
        if report:
            report(0, len(members))
        for member in members:
            if (not re.fullmatch(r"[0-9]{6}\.jpg", member.filename) or member.filename in seen
                    or not 0 < member.file_size <= 16 * 1024**2):
                raise ValueError("Das Trainingspaket enthält einen ungültigen Bildeintrag.")
            total += member.file_size
            if total > MAX_DATASET_BYTES:
                raise ValueError("Das entpackte Trainingspaket ist zu groß.")
            seen.add(member.filename)
            (directory / member.filename).write_bytes(package.read(member))
            if report and (len(seen) % 25 == 0 or len(seen) == len(members)):
                report(len(seen), len(members))
    return len(seen)


def train_command(model_id, model, directory, output, params):
    resolution = params["resolution"]
    steps = params["steps"]
    if type(steps) is not int or not 50 <= steps <= 10_000 or resolution not in model["resolutions"]:
        raise ValueError("Ungültige Trainingsschritte oder Auflösung.")
    prompt = params["prompt"]
    if not isinstance(prompt, str) or not 1 <= len(prompt) <= 1500:
        raise ValueError("Ungültige Trainingsbeschreibung.")
    options = validate_train_options(model, params.get("train_options"))
    rank = options["rank"]
    command = [
        sys.executable, "-u", str(TRAINERS / model["script"]),
        "--pretrained_model_name_or_path=" + model["train_model"], "--instance_data_dir=" + str(directory),
        "--output_dir=" + str(output), "--instance_prompt=" + prompt, "--resolution=" + str(resolution),
        "--train_batch_size=1", "--gradient_checkpointing", "--mixed_precision=bf16",
        f"--learning_rate={options['learning_rate']}", "--lr_scheduler=constant", "--lr_warmup_steps=0", "--seed=42",
        "--max_train_steps=" + str(steps), "--checkpointing_steps=" + str(steps + 1), f"--rank={rank}",
        "--use_8bit_adam", "--report_to=tensorboard", "--center_crop",
    ]
    if model.get("revision"):
        command.append("--revision=" + model["revision"])
    if model_id == "flux2-klein-4b":
        command.extend(["--offload", "--do_fp8_training", "--cache_latents", "--guidance_scale=1",
                        "--use_aspect_ratio_buckets", f"--lora_alpha={rank // 4}"])
        if options["blocks"] is not None:
            command.append("--lora_layers=" + ",".join(flux_target_modules(options["blocks"])))
    elif options["text_encoder"]:
        command.append("--train_text_encoder")
    elif model_id == "sd15":
        command.append("--pre_compute_text_embeddings")
    return command


def preparation_progress(text):
    phase = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text).strip()
    lower = phase.lower()
    if lower.startswith(("caching latents", "precomputing latents", "caching text embeddings", "precomputing text embeddings")):
        match = re.search(r"(\d+)\s*/\s*(\d+)\s*\[", phase)
        label = "Textbeschreibungen vorbereiten" if "text embeddings" in lower else "Bildmerkmale für das Training vorbereiten"
        return "dataset", label, int(match[1]) if match else None, int(match[2]) if match else None
    if lower.startswith(("fetching ", "downloading ", "download complete")):
        return "setup", "Dateien des Basismodells werden geladen", None, None
    if lower.startswith(("loading weights", "loading checkpoint shards", "loading pipeline components", "loading model")):
        return "setup", "Modellgewichte werden eingelesen", None, None
    if lower.startswith(("computing aspect ratio", "preprocessing ", "processing images")):
        return "dataset", "Bilder für die Trainingsauflösung vorbereiten", None, None
    return None


def train(inp, model_id, model, work, progress):
    archive = work / "dataset.zip"
    directory, output = work / "images", work / "adapter"
    command = train_command(model_id, model, directory, output, inp)
    progress(1, "Bilder aus R2 laden", stage="fetch")
    download(inp["input_url"], archive, MAX_DATASET_BYTES,
             lambda done, total: progress(1, "Bilder aus R2 laden", stage="fetch", completed=done, total=total))
    count = unpack_images(archive, directory,
                          lambda done, total: progress(2, "Bilder entpacken", stage="unpack", completed=done, total=total))
    archive.unlink()
    progress(3, f"Basismodell und {count} Bilder vorbereiten", stage="setup")
    tail = deque(maxlen=12)
    last_report = -1
    last_preparation = None
    last_preparation_at = 0.0
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace",
                          env={**os.environ, "TOKENIZERS_PARALLELISM": "false"}) as process:
        for line in process.stdout:
            text = line.strip()
            if text:
                tail.append(text[-320:])
            if "Steps" not in text:
                if last_report < 0 and (prepared := preparation_progress(text)):
                    stage, phase, done, total = prepared
                    now = time.monotonic()
                    if prepared != last_preparation and (now - last_preparation_at >= 2 or (total and done == total)):
                        progress(3, phase, stage=stage, completed=done, total=total)
                        last_preparation, last_preparation_at = prepared, now
                continue
            match = re.search(r"(\d+)\s*/\s*" + str(inp["steps"]) + r"\b", text)
            if match:
                step = int(match.group(1))
                percent = min(96, 4 + 92 * step // inp["steps"])
                if percent > last_report:
                    progress(percent, f"{step} / {inp['steps']} Trainingsschritte", stage="train",
                             completed=step, total=inp["steps"])
                    last_report = percent
        if process.wait():
            raise RuntimeError("Der LoRA-Trainer ist fehlgeschlagen. " + " ".join(tail)[-1400:])
    weights = output / "pytorch_lora_weights.safetensors"
    if not weights.is_file() or not 0 < weights.stat().st_size <= MAX_ADAPTER_BYTES:
        raise RuntimeError("Der Trainer hat keinen gültigen LoRA-Adapter erzeugt.")
    progress(97, "Adapter in R2 speichern", stage="save")
    upload(inp["output_url"], weights, "application/octet-stream")
    return {"images": count, "bytes": weights.stat().st_size}


def generate(inp, model, work, progress):
    import diffusers
    import torch

    size, seed, prompt = inp["size"], inp["seed"], inp["prompt"]
    count = inp.get("count", 1)
    if (type(size) is not int or size not in model["resolutions"] or type(seed) is not int
            or not 0 <= seed < 2**32 or not isinstance(prompt, str) or not 1 <= len(prompt) <= 1500
            or type(count) is not int or not 1 <= count <= 20):
        raise ValueError("Ungültige Bildparameter.")
    input_url = inp.get("input_url")
    if not input_url and not model.get("generate_without_adapter"):
        raise ValueError("Für dieses Modell ist ein LoRA-Adapter erforderlich.")
    progress(4, "LoRA-Adapter und Basismodell laden" if input_url else "Basismodell laden")
    weights = work / "adapter.safetensors"
    if input_url:
        download(input_url, weights, MAX_ADAPTER_BYTES)
    revision = {"revision": model["revision"]} if model.get("revision") else {}
    pipeline = getattr(diffusers, model["pipeline"]).from_pretrained(
        model["generate_model"], torch_dtype=torch.bfloat16, **revision)
    if input_url:
        pipeline.load_lora_weights(str(work), weight_name=weights.name)
    pipeline.enable_model_cpu_offload()
    pipeline.set_progress_bar_config(disable=True)
    steps = model["preview_steps"]
    path = work / ("images.zip" if count > 1 else "image.png")
    archive = zipfile.ZipFile(path, "w") if count > 1 else nullcontext()
    last_percent = 0
    with archive as package:
        for index in range(count):
            def step_end(_pipeline, step, _timestep, callback_kwargs):
                nonlocal last_percent
                percent = 8 + (index * steps + step + 1) * 86 // (count * steps)
                if percent > last_percent or step == 0:
                    progress(percent, f"Bild {index + 1} von {count} · Schritt {step + 1} von {steps}")
                    last_percent = percent
                return callback_kwargs

            result = pipeline(prompt=prompt, width=size, height=size, num_inference_steps=steps,
                              guidance_scale=model["guidance"],
                              generator=torch.Generator().manual_seed((seed + index) % 2**32),
                              callback_on_step_end=step_end)
            if any(getattr(result, "nsfw_content_detected", None) or []):
                raise RuntimeError(f"Der Sicherheitsfilter des Basismodells hat Bild {index + 1} zurückgehalten.")
            if package is None:
                result.images[0].save(path, format="PNG")
            else:
                image = BytesIO()
                result.images[0].save(image, format="PNG")
                package.writestr(f"image-{index + 1:02d}.png", image.getvalue())
    progress(97, "Bildserie in R2 speichern" if count > 1 else "Bild in R2 speichern")
    upload(inp["output_url"], path, "application/zip" if count > 1 else "image/png")
    return {"seed": seed, "width": size, "height": size, "count": count}


def handler(job):
    inp = job.get("input") or {}
    if inp.get("task") == "capabilities":
        yield {"synth_version": 4, "models": list(MODELS)}
        return
    model_id, task = inp.get("model"), inp.get("task")
    if model_id not in MODELS or task not in ("synth_train", "synth_train_options", "synth_generate", "synth_generate_series"):
        raise ValueError("Dieses Synthtrain-Modell oder die Aufgabe wird nicht unterstützt.")
    updates = Queue()

    def progress(percent, phase, *, stage=None, completed=None, total=None):
        update = {"percent": percent, "phase": phase}
        if stage:
            update["stage"] = stage
        if completed is not None and total:
            update.update(completed=completed, total=total)
        updates.put(("progress", update))

    def work():
        try:
            with tempfile.TemporaryDirectory(prefix="synthtrain-") as temp:
                if task in ("synth_train", "synth_train_options"):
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

