#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

output_dir="dist-manylinux"
if [[ "${1:-}" == "--output-dir" && -n "${2:-}" && -z "${3:-}" ]]; then
  output_dir="$2"
elif [[ "$#" -ne 0 ]]; then
  echo "Usage: $0 [--output-dir DIRECTORY]" >&2
  exit 2
fi

if [[ -f /opt/dtk/env.sh ]]; then
  # shellcheck disable=SC1091
  source /opt/dtk/env.sh
fi

PYTHON="${PYTHON:-python}"
command -v auditwheel >/dev/null || {
  echo "auditwheel is required to build a manylinux wheel" >&2
  exit 1
}
command -v patchelf >/dev/null || {
  echo "patchelf is required to build a manylinux wheel" >&2
  exit 1
}

if [[ -z "${SPARGE_GFX_ARCHS:-}" ]]; then
  dtk_version="${DTK_VERSION:-}"
  if [[ -z "${dtk_version}" && -r /opt/dtk/.info/rocm_version ]]; then
    dtk_version="$(tr -d '[:space:]' < /opt/dtk/.info/rocm_version)"
  fi
  dtk_digits="${dtk_version//./}"
  if [[ "${dtk_digits}" == *2604* ]]; then
    export SPARGE_GFX_ARCHS="gfx936 gfx938"
    echo "DTK 26.04 detected, using SPARGE_GFX_ARCHS=${SPARGE_GFX_ARCHS}"
  fi
fi

rm -rf -- build dist "${output_dir}"
mkdir -p dist "${output_dir}"

"${PYTHON}" setup.py bdist_wheel --dist-dir dist

shopt -s nullglob
raw_wheels=(dist/*.whl)
shopt -u nullglob
if [[ "${#raw_wheels[@]}" -ne 1 ]]; then
  echo "Expected exactly one raw wheel in dist/, found ${#raw_wheels[@]}" >&2
  exit 1
fi

torch_path="$(${PYTHON} -c 'import os, torch; print(os.path.dirname(torch.__file__))')"
if [[ ! -d "${torch_path}/lib" ]]; then
  echo "Unable to locate the PyTorch library directory" >&2
  exit 1
fi
export LD_LIBRARY_PATH="${torch_path}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

glibc_version="$(ldd --version | awk 'NR==1 {print $NF}' | tr '.' '_')"
platform="manylinux_${glibc_version}_x86_64"
echo "Repairing ${raw_wheels[0]} for ${platform}"
auditwheel show "${raw_wheels[0]}"

excludes=(
  --exclude 'libamdhip64.so*'
  --exclude 'libhsa-runtime64.so*'
  --exclude 'libhsakmt.so*'
  --exclude 'libamd_comgr.so*'
  --exclude 'libgalaxyhip.so*'
  --exclude 'libMIOpen.so*'
  --exclude 'librccl.so*'
  --exclude 'libhipblas.so*'
  --exclude 'libhipblaslt.so*'
  --exclude 'libhipfft.so*'
  --exclude 'libhiprand.so*'
  --exclude 'libhipsolver.so*'
  --exclude 'libhipsparse.so*'
  --exclude 'libhipnn.so*'
  --exclude 'librocblas.so*'
  --exclude 'librocsolver.so*'
  --exclude 'librocfft.so*'
  --exclude 'librocrand.so*'
  --exclude 'librocsparse.so*'
  --exclude 'librocm_smi64.so*'
  --exclude 'librocfft-device-*.so*'
  --exclude 'libc10.so*'
  --exclude 'libc10_hip.so*'
  --exclude 'libtorch_cpu.so*'
  --exclude 'libtorch_hip.so*'
  --exclude 'libtorch_python.so*'
  --exclude 'libtorch.so*'
)

auditwheel repair --plat "${platform}" --strip "${excludes[@]}" \
  --wheel-dir "${output_dir}" "${raw_wheels[0]}"

shopt -s nullglob
repaired_wheels=("${output_dir}"/*manylinux*.whl)
shopt -u nullglob
if [[ "${#repaired_wheels[@]}" -ne 1 ]]; then
  echo "Expected exactly one repaired manylinux wheel in ${output_dir}, found ${#repaired_wheels[@]}" >&2
  exit 1
fi
echo "Built manylinux wheel: ${repaired_wheels[0]}"
