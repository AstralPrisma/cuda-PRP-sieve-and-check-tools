#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
tool_dir="$(cd -- "${script_dir}/.." && pwd)"
out_dir="${1:-${tool_dir}/build}"
if (( $# > 0 )); then shift; fi
if (( $# > 0 )); then
  architectures=("$@")
else
  architectures=(sm_86 sm_89 sm_100 sm_120)
fi

if [[ -n "${NVCC:-}" ]]; then
  nvcc_bin="${NVCC}"
elif command -v nvcc >/dev/null 2>&1; then
  nvcc_bin="nvcc"
elif [[ -x /usr/local/cuda-12.8/bin/nvcc ]]; then
  nvcc_bin="/usr/local/cuda-12.8/bin/nvcc"
elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
  nvcc_bin="/usr/local/cuda/bin/nvcc"
else
  printf 'nvcc not found; set NVCC to its full path\n' >&2
  exit 127
fi

mkdir -p "${out_dir}"
out_dir="$(cd -- "${out_dir}" && pwd)"
cd "${tool_dir}"

pids=()
built=()
for arch in "${architectures[@]}"; do
  [[ "${arch}" =~ ^sm_[0-9]+$ ]] || { printf 'Invalid architecture: %s\n' "${arch}" >&2; exit 2; }
  "${nvcc_bin}" -O3 -std=c++17 --threads 1 -arch="${arch}" \
    --default-stream per-thread --cudart=static \
    -Xcompiler=-static-libstdc++,-static-libgcc,-pthread \
    -o "${out_dir}/CSSV_${arch}" src/CSSV.cu -ldl &
  pids+=($!)
  built+=("${arch}")
done

for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    printf 'Build failed for CSSV_%s\n' "${built[$i]}" >&2
    exit 1
  fi
done
