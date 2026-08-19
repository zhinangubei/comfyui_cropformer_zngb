"""Installer for comfyui_cropformer_zngb.

Automates the heavy setup that CropFormer entity segmentation requires:

  1. Clone the CropFormer source (qqlu/Entity) into ``third_party/Entity``.
  2. Install ``detectron2`` (from source; it needs a C++/CUDA toolchain).
  3. Build the custom MSDeformAttn CUDA op used by the mask2former pixel decoder.

Run it from the node package folder using the *same* Python interpreter that
ComfyUI uses, e.g. on this machine::

    & 'D:\\conda-envs\\comfyui-CU124-PY311\\python.exe' install.py

Every step is optional and guarded: failures are logged with actionable hints
instead of aborting the whole script, so you can re-run it after fixing an
individual problem. Nothing here is destructive.
"""

from __future__ import annotations

import os
import shutil
import sys
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
THIRD_PARTY = os.path.join(HERE, "third_party")
ENTITY_DIR = os.path.join(THIRD_PARTY, "Entity")
CROPFORMER_ROOT = os.path.join(ENTITY_DIR, "Entityv2", "CropFormer")
OPS_DIR = os.path.join(CROPFORMER_ROOT, "mask2former", "modeling", "pixel_decoder", "ops")

ENTITY_REPO = "https://github.com/qqlu/Entity.git"
DETECTRON2_REPO = "https://github.com/facebookresearch/detectron2.git"

PY = sys.executable

_VS_ENV_KEYS = (
    "VSINSTALLDIR", "VCINSTALLDIR", "VCToolsInstallDir", "VCToolsRedistDir",
    "VSCMD_VER", "VSCMD_VCVARSALL_INIT", "VSCMD_ARG_HOST_ARCH",
    "VSCMD_ARG_TGT_ARCH", "VSCMD_ARG_app_plat", "VisualStudioVersion",
    "WindowsSdkDir", "WindowsSDKVersion", "WindowsSDKLibVersion",
    "WindowsSdkBinPath", "WindowsSdkVerBinPath", "UniversalCRTSdkDir",
    "UCRTVersion", "INCLUDE", "LIB", "LIBPATH",
)


def _run(cmd: list[str], cwd: str | None = None) -> int:
    print(f"\n>>> {' '.join(cmd)}  (cwd={cwd or os.getcwd()})", flush=True)
    return subprocess.call(cmd, cwd=cwd)


def _pip(*args: str) -> int:
    return _run([PY, "-m", "pip", *args])


def _windows_build(cmd: list[str], cwd: str | None = None) -> int:
    """Run a compiler command in a clean Visual Studio x64 environment."""
    if os.name != "nt":
        return _run(cmd, cwd=cwd)

    candidates = [
        os.path.join(
            os.environ.get("ProgramFiles", r"C:\Program Files"),
            "Microsoft Visual Studio", "2022", edition,
            "VC", "Auxiliary", "Build", "vcvars64.bat",
        )
        for edition in ("Community", "BuildTools", "Professional", "Enterprise")
    ]
    vcvars = next((path for path in candidates if os.path.isfile(path)), None)
    if vcvars is None:
        print("[fail] Visual Studio 2022 C++ build tools were not found.")
        return 1

    env = os.environ.copy()
    for key in _VS_ENV_KEYS:
        env.pop(key, None)
    command = subprocess.list2cmdline(cmd)
    build_command = (
        f'call "{vcvars}" && set DISTUTILS_USE_SDK=1 && set MSSdk=1 '
        f'&& set MAX_JOBS=4 && {command}'
    )
    print(f"\n>>> {build_command}  (cwd={cwd or os.getcwd()})", flush=True)
    return subprocess.call(["cmd.exe", "/d", "/s", "/c", build_command], cwd=cwd, env=env)


# ---------------------------------------------------------------------------
def clone_source() -> bool:
    """Clone the CropFormer source if not already present."""
    if os.path.isdir(os.path.join(CROPFORMER_ROOT, "mask2former")):
        print("[ok] CropFormer source already present:", CROPFORMER_ROOT)
        return True
    os.makedirs(THIRD_PARTY, exist_ok=True)
    if os.path.isdir(ENTITY_DIR):
        print("[..] Entity folder exists but incomplete; pulling latest")
        _run(["git", "pull"], cwd=ENTITY_DIR)
    else:
        rc = _run(["git", "clone", "--depth", "1", ENTITY_REPO, ENTITY_DIR])
        if rc != 0:
            print("[fail] git clone failed. Install git, or manually place the "
                  "source at:", CROPFORMER_ROOT)
            return False
    ok = os.path.isdir(os.path.join(CROPFORMER_ROOT, "mask2former"))
    print(("[ok] " if ok else "[fail] ") + "CropFormer source at " + CROPFORMER_ROOT)
    return ok


def install_python_deps() -> None:
    """Install the lighter Python dependencies (not the compiled ones)."""
    _pip("install", "-r", os.path.join(HERE, "requirements.txt"))


def patch_cropformer_source() -> None:
    """Apply small runtime compatibility fixes to the official source."""
    dataset_file = os.path.join(
        CROPFORMER_ROOT,
        "mask2former",
        "data",
        "datasets",
        "register_entityv2_semseg_150.py",
    )
    if not os.path.isfile(dataset_file):
        return
    with open(dataset_file, encoding="utf-8") as file:
        source = file.read()
    patched = source.replace("import mmcv\n", "").replace(
        "    infos = mmcv.list_from_file(txt_path)",
        '    with open(txt_path, encoding="utf-8") as file:\n'
        "        infos = [line.strip() for line in file if line.strip()]",
    )
    if patched != source:
        with open(dataset_file, "w", encoding="utf-8", newline="\n") as file:
            file.write(patched)
        print("[ok] Removed legacy mmcv dependency from dataset registration.")

    crop_file = os.path.join(
        CROPFORMER_ROOT,
        "mask2former",
        "data",
        "dataset_mappers",
        "crop_augmentations.py",
    )
    if not os.path.isfile(crop_file):
        return
    with open(crop_file, encoding="utf-8") as file:
        source = file.read()
    marker = "        else:\n            crop_indexes = [i for i in range(self.sample_num)]"
    replacement = (
        "        else:\n"
        "            crop_axises = crop_axises[:self.sample_num]\n"
        "            crop_indexes = [i for i in range(self.sample_num)]"
    )
    patched = source.replace(marker, replacement)
    if patched != source:
        with open(crop_file, "w", encoding="utf-8", newline="\n") as file:
            file.write(patched)
        print("[ok] Enabled configurable CropFormer test crop counts.")


def install_detectron2() -> bool:
    """Install detectron2. Returns True if importable afterwards."""
    try:
        import detectron2  # noqa: F401
        print("[ok] detectron2 already installed:", detectron2.__version__)
        return True
    except Exception:
        pass

    print("[..] Installing detectron2 from source (needs a C++/CUDA toolchain)…")
    source_dir = os.path.join(THIRD_PARTY, "detectron2")
    if not os.path.isdir(source_dir):
        os.makedirs(THIRD_PARTY, exist_ok=True)
        rc = _run(["git", "clone", "--depth", "1", DETECTRON2_REPO, source_dir])
        if rc != 0:
            print("[fail] Could not clone detectron2 source.")
            return False
    install_cmd = [PY, "-m", "pip", "install", "--no-build-isolation", source_dir]
    rc = _windows_build(install_cmd) if os.name == "nt" else _run(install_cmd)
    if rc != 0:
        print(
            "[fail] detectron2 install failed.\n"
            "  On Windows you need Visual Studio Build Tools (Desktop C++) and a\n"
            "  matching CUDA toolkit. See\n"
            "  https://detectron2.readthedocs.io/en/latest/tutorials/install.html"
        )
        return False
    try:
        import detectron2  # noqa: F401
        print("[ok] detectron2 installed:", detectron2.__version__)
        return True
    except Exception as exc:
        print("[fail] detectron2 imported failed after install:", exc)
        return False


def build_msdeformattn() -> bool:
    """Build the custom MSDeformAttn op used by mask2former."""
    if not os.path.isfile(os.path.join(OPS_DIR, "setup.py")):
        print("[skip] MSDeformAttn ops setup.py not found:", OPS_DIR)
        return False
    print("[..] Building MSDeformAttn CUDA op…")
    build_dir = OPS_DIR
    temporary_dir = None
    if os.name == "nt":
        # PyTorch/Ninja repeats the source path below build/temp; the official
        # repository location exceeds Windows' traditional 260-char limit.
        temporary_dir = tempfile.mkdtemp(prefix="cfops_", dir=os.environ.get("SystemDrive", "C:") + os.sep)
        build_dir = os.path.join(temporary_dir, "ops")
        shutil.copytree(OPS_DIR, build_dir, ignore=shutil.ignore_patterns("build", "*.egg-info"))
    try:
        build_cmd = [PY, "setup.py", "build", "install"]
        rc = _windows_build(build_cmd, cwd=build_dir) if os.name == "nt" else _run(build_cmd, cwd=build_dir)
    finally:
        if temporary_dir:
            shutil.rmtree(temporary_dir, ignore_errors=True)
    if rc != 0:
        print(
            "[fail] MSDeformAttn build failed. Ensure CUDA toolkit + a C++ "
            "compiler are available and that CUDA_HOME points to your toolkit."
        )
        return False
    print("[ok] MSDeformAttn op built.")
    return True


def main() -> None:
    print("=" * 70)
    print("comfyui_cropformer_zngb installer")
    print("Python:", PY)
    print("=" * 70)

    step_source = clone_source()
    if step_source:
        patch_cropformer_source()
    install_python_deps()
    step_d2 = install_detectron2()
    step_ops = build_msdeformattn() if step_source else False

    print("\n" + "=" * 70)
    print("Summary:")
    print(f"  CropFormer source : {'OK' if step_source else 'MISSING'}")
    print(f"  detectron2        : {'OK' if step_d2 else 'FAILED'}")
    print(f"  MSDeformAttn op   : {'OK' if step_ops else 'FAILED/SKIPPED'}")
    print("=" * 70)
    print(
        "\nNext: download a CropFormer checkpoint into models/cropformer/, e.g.\n"
        "  CropFormer_hornet_3x_03823a.pth  (Hornet-L, best quality)\n"
        "from https://huggingface.co/datasets/qqlu1992/Adobe_EntitySeg\n"
        "then restart ComfyUI."
    )


if __name__ == "__main__":
    main()
