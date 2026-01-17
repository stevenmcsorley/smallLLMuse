import base64
from io import BytesIO
from typing import Optional

import torch
from diffusers import AmusedPipeline
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="aMUSEd Image Generator", version="1.0.0")


def build_pipeline() -> AmusedPipeline:
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    pipe = AmusedPipeline.from_pretrained(
        "amused/amused-256",
        torch_dtype=dtype,
        trust_remote_code=True
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    if device == "cpu":
        pipe.enable_attention_slicing()
    return pipe


generator = build_pipeline()


class ImageRequest(BaseModel):
    prompt: str
    num_inference_steps: Optional[int] = 15
    guidance_scale: Optional[float] = 7.5
    seed: Optional[int] = None
    negative_prompt: Optional[str] = None


@app.post("/api/image")
def generate_image(req: ImageRequest):
    prompt = (req.prompt or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="prompt is required")

    steps = max(1, min(req.num_inference_steps or 15, 60))
    guidance = float(req.guidance_scale or 7.5)

    generator_kwargs = {
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "output_type": "pil"
    }
    if req.seed is not None:
        generator_kwargs["generator"] = torch.Generator(device=generator.device).manual_seed(int(req.seed))
    negative = (req.negative_prompt or "").strip()
    if negative:
        generator_kwargs["negative_prompt"] = negative

    with torch.inference_mode():
        output = generator(prompt, **generator_kwargs)

    images = getattr(output, "images", None)
    if not images:
        raise HTTPException(status_code=500, detail="generation failed")

    img = images[0]
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return {"image": encoded}

