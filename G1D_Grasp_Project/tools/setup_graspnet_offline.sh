#!/usr/bin/env bash
# File-only environment bootstrap. Intentionally never downloads model weights.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
runtime="${G1D_GRASPNET_RUNTIME:-$HOME/.local/share/g1d-graspnet}"
conda_bin="${G1D_CONDA_BIN:-$HOME/miniconda3/bin/conda}"
seed_python="${G1D_PYTHON310:-$HOME/miniconda3/envs/anygrasp/bin/python}"
mkdir -p "$runtime"
unset PYTHONPATH PYTHONHOME
"$seed_python" -c 'import sys; assert sys.version_info[:2] == (3,10), "Python 3.10 required"'
[[ -x "$runtime/venv310/bin/python" ]] || "$seed_python" -m venv "$runtime/venv310"
python="$runtime/venv310/bin/python"
"$python" -m pip install 'pip==25.0.1' 'setuptools==75.8.0' 'wheel==0.48.0'
"$python" -m pip install 'torch==2.2.2+cu121' --extra-index-url https://download.pytorch.org/whl/cu121
"$python" -m pip install -r "$root/config/graspnet_offline.requirements.txt"
if [[ ! -x "$runtime/cuda/bin/nvcc" ]]; then
    "$conda_bin" create -y -p "$runtime/cuda" -c nvidia/label/cuda-12.1.1 cuda-nvcc cuda-cudart-dev cuda-cccl
fi
[[ -d "$runtime/graspnet-baseline/.git" ]] || git clone https://github.com/graspnet/graspnet-baseline.git "$runtime/graspnet-baseline"
[[ -d "$runtime/graspnetAPI/.git" ]] || git clone https://github.com/graspnet/graspnetAPI.git "$runtime/graspnetAPI"
"$python" - "$root" "$runtime" <<'PY'
import json, subprocess, sys
from pathlib import Path
root,runtime=map(Path,sys.argv[1:])
lock=json.loads((root/'config/graspnet_offline.lock.json').read_text())
for name,key in [('graspnet-baseline','baseline_commit'),('graspnetAPI','api_commit')]:
    path=runtime/name
    head=subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
    if head != lock[key]:
        if subprocess.check_output(['git','-C',str(path),'status','--porcelain'],text=True).strip():
            raise RuntimeError(f'{name}: dirty checkout at unexpected commit')
        subprocess.run(['git','-C',str(path),'checkout','--detach',lock[key]],check=True)
p=runtime/'graspnet-baseline/dataset/graspnet_dataset.py'
b=p.read_bytes()
old=b'from torch._six import container_abcs'
new=b'import collections.abc as container_abcs'
if old in b:
    p.write_bytes(b.replace(old,new))
elif new not in b:
    raise RuntimeError('unexpected dataset source: compatibility fix needs review')
PY
export CUDA_HOME="$runtime/cuda"
export PATH="$runtime/cuda/bin:$runtime/venv310/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2
export CPATH
CPATH="$("$python" -c 'import site,pathlib; print(":".join(str(p) for p in pathlib.Path(site.getsitepackages()[0]).glob("nvidia/*/include")))')"
for module in pointnet2 knn; do
    (cd "$runtime/graspnet-baseline/$module" && "$python" -m pip install . --no-build-isolation --no-deps)
done
"$python" -m pip install "$runtime/graspnetAPI" --no-build-isolation --no-deps
"$python" -m pip check
"$python" -m pip freeze > "$runtime/environment.freeze.txt"
"$conda_bin" list -p "$runtime/cuda" --explicit > "$runtime/cuda.explicit.txt"
"$python" "$root/tools/graspnet_environment_manifest.py" --runtime "$runtime"
echo "Environment ready. Official checkpoint must be registered separately."
