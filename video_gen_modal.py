"""
AI Video Generation — Modal App

Runs Wan2.2 T2V-A14B on an H100 GPU in the Modal cloud.
Called from run.py via `modal run video_gen_modal.py`.
"""

import modal

# --- Modal app and volumes ---

app = modal.App("ai-video-gen")

model_cache_vol = modal.Volume.from_name(
    "ai-video-gen-model-cache", create_if_missing=True
)
outputs_vol = modal.Volume.from_name(
    "ai-video-gen-outputs", create_if_missing=True
)

MODEL_ID = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
MODEL_CACHE_DIR = "/model-cache"
OUTPUTS_DIR = "/outputs"

# --- Container image ---

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install(
        "torch==2.5.1",
        "torchvision",
        "transformers>=4.49.0",
        "accelerate>=0.34.0",
        "sentencepiece",
        "huggingface-hub>=0.27.0",
        "imageio>=2.36.0",
        "imageio-ffmpeg>=0.5.1",
        "diffusers>=0.33.0",
        "ftfy",
    )
)


# --- GPU inference class ---

@app.cls(
    image=image,
    gpu="H100",
    cpu=8.0,
    memory=65536,  # 64 GB
    timeout=3600,  # 1 hour
    scaledown_window=300,  # 5 min scaledown
    volumes={
        MODEL_CACHE_DIR: model_cache_vol,
        OUTPUTS_DIR: outputs_vol,
    },
)
class VideoGenerator:
    @modal.enter()
    def load_model(self):
        import torch
        from diffusers import AutoencoderKLWan, WanPipeline

        print("Loading Wan2.2 T2V-A14B model...")

        vae = AutoencoderKLWan.from_pretrained(
            MODEL_ID,
            subfolder="vae",
            torch_dtype=torch.float32,
            cache_dir=MODEL_CACHE_DIR,
        )

        self.pipe = WanPipeline.from_pretrained(
            MODEL_ID,
            vae=vae,
            torch_dtype=torch.bfloat16,
            cache_dir=MODEL_CACHE_DIR,
        )
        # Fix: UMT5 embed_tokens.weight must be tied to shared.weight.
        # The checkpoint omits it (relies on weight tying), but diffusers/
        # transformers may not re-tie automatically, leaving it random.
        te = self.pipe.text_encoder
        if hasattr(te, "shared") and hasattr(te, "encoder"):
            te.encoder.embed_tokens.weight = te.shared.weight
            print("Fixed text encoder embed_tokens weight tying.")

        self.pipe.enable_model_cpu_offload()
        self.pipe.vae.enable_slicing()
        self.pipe.vae.enable_tiling()

        # Set default flow_shift (adjusted per-resolution at generate time)
        self.pipe.scheduler.config.flow_shift = 5.0

        # Persist downloaded weights
        model_cache_vol.commit()
        print("Model loaded successfully.")

    @modal.method()
    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1280,
        height: int = 720,
        num_frames: int = 81,
        guidance_scale: float = 4.0,
        guidance_scale_2: float = 3.0,
        seed: int = -1,
    ) -> str:
        import torch
        from diffusers.utils import export_to_video

        print(f"Generating {num_frames} frames at {width}x{height}...")
        print(f"Prompt: {prompt}")

        generator = None
        if seed >= 0:
            generator = torch.Generator(device="cuda").manual_seed(seed)

        default_negative = (
            "Bright tones, overexposed, static, blurred details, subtitles, "
            "style, works, paintings, images, static, overall gray, worst quality, "
            "low quality, JPEG artifacts, ugly, incomplete, extra fingers, "
            "poorly drawn hands, poorly drawn face, deformed, disfigured, "
            "misshapen limbs, fused fingers, still picture, messy background, "
            "three legs, many people in the background, walking backwards"
        )

        if not negative_prompt:
            negative_prompt = default_negative

        # Set flow_shift based on resolution (5.0 for 720p, 3.0 for 480p)
        self.pipe.scheduler.config.flow_shift = 5.0 if height >= 720 else 3.0

        output = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_frames=num_frames,
            num_inference_steps=50,
            guidance_scale=guidance_scale,
            guidance_scale_2=guidance_scale_2,
            generator=generator,
        )

        frames = output.frames[0]

        # Build output filename
        import time
        import re

        timestamp = int(time.time())
        slug = re.sub(r"[^a-z0-9]+", "_", prompt.lower())[:40].strip("_")
        filename = f"wan_{timestamp}_{slug}.mp4"
        output_path = f"{OUTPUTS_DIR}/{filename}"

        export_to_video(frames, output_path, fps=16)
        outputs_vol.commit()

        print(f"Video saved to cloud: {filename}")
        return filename


# --- Local entrypoint ---

@app.local_entrypoint()
def main(
    prompt: str,
    negative_prompt: str = "",
    resolution: str = "720p",
    duration: int = 5,
    guidance_scale: float = 4.0,
    guidance_scale_2: float = 3.0,
    seed: int = -1,
    output_dir: str = "./generated_videos",
):
    import os

    # Resolution mapping
    if resolution == "480p":
        width, height = 832, 480
    else:
        width, height = 1280, 720

    # Duration to frames (16 FPS, Wan2.2 needs 4k+1 frames)
    # Wan2.2 generates in multiples of 4 frames + 1
    # 5s at 16fps = 80 frames -> nearest valid = 81
    # 3s at 16fps = 48 frames -> nearest valid = 49
    target_frames = duration * 16
    num_frames = ((target_frames + 3) // 4) * 4 + 1

    print(f"Settings: {width}x{height}, {num_frames} frames ({duration}s), "
          f"guidance={guidance_scale}, guidance_2={guidance_scale_2}, seed={seed}")

    generator = VideoGenerator()
    filename = generator.generate.remote(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        num_frames=num_frames,
        guidance_scale=guidance_scale,
        guidance_scale_2=guidance_scale_2,
        seed=seed,
    )

    # Download video from Modal Volume to local
    os.makedirs(output_dir, exist_ok=True)
    local_path = os.path.join(output_dir, filename)

    print(f"Downloading video to local machine...")

    # Read from the outputs volume (read_file returns a generator of bytes)
    with open(local_path, "wb") as f:
        for chunk in outputs_vol.read_file(filename):
            f.write(chunk)

    # Clean up the remote file
    outputs_vol.remove_file(filename)

    abs_path = os.path.abspath(local_path)
    print(f"Video saved to: {abs_path}")
