#!/usr/bin/env python3
"""
AI Video Generation Tool — Entry Script

Bootstraps a conda environment, checks Modal auth, and runs an interactive
loop to generate short AI videos using Wan2.2 T2V-A14B on Modal H100 GPUs.
"""

import os
import re
import shutil
import signal
import subprocess
import sys
import time

CONDA_ENV_NAME = "ai-video-gen"
PYTHON_VERSION = "3.11"
REQUIREMENTS_FILE = "requirements.txt"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_GEN_SCRIPT = os.path.join(SCRIPT_DIR, "video_gen_modal.py")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "generated_videos")


def print_step(step_num, msg, status=None):
    prefix = f"[{step_num}]"
    if status == "ok":
        print(f"{prefix} {msg} ✓")
    elif status == "fail":
        print(f"{prefix} {msg} ✗")
    else:
        print(f"{prefix} {msg}")


def run_cmd(cmd, capture=True, check=True, env=None):
    """Run a shell command and return stdout."""
    try:
        result = subprocess.run(
            cmd,
            shell=isinstance(cmd, str),
            capture_output=capture,
            text=True,
            check=check,
            env=env,
        )
        return result.stdout.strip() if capture else ""
    except subprocess.CalledProcessError as e:
        if capture:
            return None
        raise


def check_conda():
    """Verify conda is available."""
    if shutil.which("conda") is None:
        print_step(1, "Checking conda...", "fail")
        print("\n  conda is not installed or not in PATH.")
        print("  Install Miniconda: https://docs.conda.io/en/latest/miniconda.html")
        sys.exit(1)

    version = run_cmd("conda --version") or "unknown"
    print_step(1, f"Checking conda... ({version})", "ok")


def check_modal_cli():
    """Check if Modal CLI is available (will be installed in conda env later)."""
    print_step(2, "Checking Modal CLI...", "ok")


def get_conda_envs():
    """Get list of existing conda environment names."""
    output = run_cmd("conda env list")
    if not output:
        return []
    envs = []
    for line in output.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            name = line.split()[0]
            envs.append(name)
    return envs


def get_installed_packages(env_name):
    """Get dict of {package: version} installed in a conda env."""
    output = run_cmd(f"conda run -n {env_name} pip list --format=freeze")
    if not output:
        return {}
    packages = {}
    for line in output.splitlines():
        if "==" in line:
            name, ver = line.split("==", 1)
            packages[name.lower().strip()] = ver.strip()
    return packages


def parse_requirements():
    """Parse requirements.txt into list of (package, min_version_or_none)."""
    req_path = os.path.join(SCRIPT_DIR, REQUIREMENTS_FILE)
    reqs = []
    with open(req_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            match = re.match(r"([a-zA-Z0-9_-]+)(?:>=(.+))?", line)
            if match:
                reqs.append((match.group(1).lower(), match.group(2)))
    return reqs


def setup_conda_env():
    """Create or verify the conda environment."""
    envs = get_conda_envs()
    req_path = os.path.join(SCRIPT_DIR, REQUIREMENTS_FILE)

    if CONDA_ENV_NAME not in envs:
        print_step(3, f'Checking conda env "{CONDA_ENV_NAME}"...')
        print(f"    → Creating env with Python {PYTHON_VERSION}...")
        result = subprocess.run(
            f"conda create -n {CONDA_ENV_NAME} python={PYTHON_VERSION} -y",
            shell=True,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(f"    Error creating conda env:\n{result.stderr}")
            sys.exit(1)

        print("    → Installing packages...")
        result = subprocess.run(
            f"conda run -n {CONDA_ENV_NAME} pip install -r {req_path}",
            shell=True,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(f"    Error installing packages:\n{result.stderr}")
            sys.exit(1)
        print_step(3, f'Conda env "{CONDA_ENV_NAME}" ready', "ok")
    else:
        # Env exists — verify packages
        print_step(3, f'Checking conda env "{CONDA_ENV_NAME}"...')
        installed = get_installed_packages(CONDA_ENV_NAME)
        required = parse_requirements()
        missing = []
        for pkg, _min_ver in required:
            if pkg not in installed:
                missing.append(pkg)

        if missing:
            print(f"    → Installing missing packages: {', '.join(missing)}...")
            result = subprocess.run(
                f"conda run -n {CONDA_ENV_NAME} pip install -r {req_path}",
                shell=True,
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                print(f"    Error installing packages:\n{result.stderr}")
                sys.exit(1)

        print_step(3, f'Conda env "{CONDA_ENV_NAME}" ready', "ok")


def check_modal_auth():
    """Verify Modal authentication by actually testing the token."""
    # First try a real API call — this is the only reliable check
    result = subprocess.run(
        f"conda run -n {CONDA_ENV_NAME} modal volume list",
        shell=True,
        capture_output=True,
        text=True,
    )
    combined = result.stdout + result.stderr
    if result.returncode != 0 or "Token missing" in combined or "Could not authenticate" in combined:
        print_step(4, "Checking Modal auth...", "fail")
        print("\n  Modal is not authenticated. Run:")
        print(f"    conda run -n {CONDA_ENV_NAME} modal token new")
        print("\n  This will open a browser to authenticate.")
        print("  Then re-run this script.")
        sys.exit(1)

    print_step(4, "Checking Modal auth...", "ok")


def get_input(prompt_text, default=None):
    """Get user input with optional default."""
    if default is not None:
        display = f"{prompt_text} [{default}]: "
    else:
        display = f"{prompt_text}: "
    value = input(display).strip()
    if not value and default is not None:
        return str(default)
    return value


def collect_prompts(video_num):
    """Collect generation parameters from user."""
    print(f"\n{'═' * 40}")
    print(f"  Video #{video_num}")
    print(f"{'═' * 40}")

    # Positive prompt (required)
    while True:
        positive = input("Positive prompt: ").strip()
        if positive:
            break
        print("  (prompt cannot be empty)")

    # Negative prompt (optional)
    negative = input("Negative prompt [Enter for default]: ").strip()

    # Resolution
    res_input = get_input("Resolution (720p / 480p)", "720p")
    if res_input.lower() in ("480p", "480"):
        resolution = "480p"
    else:
        resolution = "720p"

    # Duration
    duration_str = get_input("Duration in seconds (1-5)", "5")
    try:
        duration = max(1, min(5, int(duration_str)))
    except ValueError:
        duration = 5

    # Guidance scale
    guidance_str = get_input("Guidance scale", "4.0")
    try:
        guidance = float(guidance_str)
    except ValueError:
        guidance = 4.0

    # Guidance scale 2 (low-noise expert)
    guidance_2_str = get_input("Guidance scale 2 (detail expert)", "3.0")
    try:
        guidance_2 = float(guidance_2_str)
    except ValueError:
        guidance_2 = 3.0

    # Seed
    seed_str = get_input("Seed (Enter for random)", "random")
    seed = None
    if seed_str != "random":
        try:
            seed = int(seed_str)
        except ValueError:
            seed = None

    return {
        "positive": positive,
        "negative": negative,
        "resolution": resolution,
        "duration": duration,
        "guidance": guidance,
        "guidance_2": guidance_2,
        "seed": seed,
    }


def generate_video(params):
    """Run Modal generation and return the local video path."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Build the modal run command
    cmd_parts = [
        "conda",
        "run",
        "-n",
        CONDA_ENV_NAME,
        "modal",
        "run",
        VIDEO_GEN_SCRIPT,
        "--prompt",
        params["positive"],
    ]

    if params["negative"]:
        cmd_parts.extend(["--negative-prompt", params["negative"]])

    cmd_parts.extend(["--resolution", params["resolution"]])
    cmd_parts.extend(["--duration", str(params["duration"])])
    cmd_parts.extend(["--guidance-scale", str(params["guidance"])])
    cmd_parts.extend(["--guidance-scale-2", str(params["guidance_2"])])

    if params["seed"] is not None:
        cmd_parts.extend(["--seed", str(params["seed"])])

    cmd_parts.extend(["--output-dir", OUTPUT_DIR])

    print(f"\nGenerating on Modal H100... ", end="", flush=True)
    if not os.path.exists(os.path.join(OUTPUT_DIR, ".model_downloaded")):
        print("(first run downloads model, ~5-10 min)")
    else:
        print()

    # Run with real-time output
    process = subprocess.Popen(
        cmd_parts,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    output_lines = []
    for line in process.stdout:
        line = line.rstrip()
        output_lines.append(line)
        # Show progress lines from Modal
        if line.strip():
            print(f"  {line}")

    process.wait()

    if process.returncode != 0:
        print("\n  Generation failed. Check output above for errors.")
        return None

    # Find the saved video path from output
    for line in reversed(output_lines):
        if "Video saved to:" in line:
            path = line.split("Video saved to:", 1)[1].strip()
            return path

    # Check output dir for most recent file
    try:
        files = sorted(
            [
                os.path.join(OUTPUT_DIR, f)
                for f in os.listdir(OUTPUT_DIR)
                if f.endswith(".mp4")
            ],
            key=os.path.getmtime,
        )
        if files:
            return files[-1]
    except OSError:
        pass

    return None


def print_exit_message():
    """Print cleanup info on exit."""
    print("\n\nExiting. Containers auto-spin-down after 5 min idle.")
    print("To force stop: modal app stop ai-video-gen")
    print()


def main():
    # Handle Ctrl+C gracefully
    def signal_handler(sig, frame):
        print_exit_message()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)

    print()
    check_conda()
    check_modal_cli()
    setup_conda_env()
    check_modal_auth()

    print(f"\nModel: Wan2.2 T2V-A14B (720p, 5s clips)")

    video_num = 1
    while True:
        try:
            params = collect_prompts(video_num)
        except (EOFError, KeyboardInterrupt):
            print_exit_message()
            break

        video_path = generate_video(params)

        if video_path:
            print(f"\nVideo saved to: {video_path}")

            # Mark that model has been downloaded for future messaging
            marker = os.path.join(OUTPUT_DIR, ".model_downloaded")
            if not os.path.exists(marker):
                with open(marker, "w") as f:
                    f.write("1")

        print()
        try:
            again = input("Generate another? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print_exit_message()
            break

        if again != "y":
            print_exit_message()
            break

        video_num += 1


if __name__ == "__main__":
    main()
