"""Run Linux-only tests (real bash sandboxes) in a Modal container with the eval image.

    uv run modal run infra/run_tests.py                       # tests/test_loop.py
    uv run modal run infra/run_tests.py --args "tests/test_loop.py -k clm -x"
"""

from pathlib import Path

import modal

from infra.run_eval import base_image, hf_cache, with_local_code

ROOT = Path(__file__).parent.parent
image = with_local_code(base_image).add_local_dir(ROOT / "tests", "/root/tests")
app = modal.App("teachclm-tests")


@app.function(image=image, timeout=30 * 60, cpu=2, memory=4096, volumes={"/root/.cache/huggingface": hf_cache},
              secrets=[modal.Secret.from_name("teachclm-api-key")])
def run(args: str) -> tuple[int, str]:
    import subprocess

    proc = subprocess.run(["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", *args.split()],
                          cwd="/root", capture_output=True, text=True)
    return proc.returncode, proc.stdout[-20000:] + proc.stderr[-5000:]


@app.local_entrypoint()
def main(args: str = "tests/test_loop.py"):
    rc, out = run.remote(args)
    print(out)
    print("PASS" if rc == 0 else f"FAIL (exit {rc})")
