#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
tool_dir="$(cd -- "${script_dir}/.." && pwd)"
src_dir="${tool_dir}/src"
out_dir="${1:-${tool_dir}/build}"
if (( $# > 0 )); then shift; fi
if (( $# > 0 )); then architectures=("$@"); else architectures=(sm_86 sm_89 sm_100 sm_120); fi

if [[ -n "${NVCC:-}" ]]; then
  nvcc_bin="${NVCC}"
elif command -v nvcc >/dev/null 2>&1; then
  nvcc_bin="$(command -v nvcc)"
elif [[ -x /usr/local/cuda-12.8/bin/nvcc ]]; then
  nvcc_bin="/usr/local/cuda-12.8/bin/nvcc"
elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
  nvcc_bin="/usr/local/cuda/bin/nvcc"
else
  printf 'nvcc not found; set NVCC to its full path\n' >&2
  exit 127
fi

include_args=()
if [[ -n "${BOOST_ROOT:-}" ]]; then
  [[ -f "${BOOST_ROOT}/boost/multiprecision/cpp_int.hpp" ]] || {
    printf 'BOOST_ROOT must contain boost/multiprecision/cpp_int.hpp\n' >&2
    exit 1
  }
  boost_relative="$(realpath --relative-to="${src_dir}" "${BOOST_ROOT}")"
  include_args+=("-I${boost_relative}")
fi

gmp_args=()
gmp_lib=()
if [[ -n "${GMP_ROOT:-}" ]]; then
  [[ -f "${GMP_ROOT}/include/gmp.h" && -f "${GMP_ROOT}/lib/libgmp.a" ]] || {
    printf 'GMP_ROOT must contain include/gmp.h and lib/libgmp.a\n' >&2
    exit 1
  }
  gmp_args+=("-DCSPS_USE_GMP" "-I${GMP_ROOT}/include")
  gmp_lib+=("${GMP_ROOT}/lib/libgmp.a")
fi

mkdir -p -- "${out_dir}"
out_dir="$(cd -- "${out_dir}" && pwd)"
cd -- "${src_dir}"

pids=()
built=()
for arch in "${architectures[@]}"; do
  [[ "${arch}" =~ ^sm_[0-9]+$ ]] || { printf 'Invalid architecture: %s\n' "${arch}" >&2; exit 1; }
  (
    obj_dir="${out_dir}/.obj_${arch}"
    mkdir -p "${obj_dir}"
    "${nvcc_bin}" -O3 -std=c++17 --threads 1 -arch="${arch}" \
      --default-stream per-thread --cudart=static \
      -Xcompiler=-static-libstdc++,-static-libgcc,-pthread \
      "${include_args[@]}" "${gmp_args[@]}" \
      -c CSPS.cu -o "${obj_dir}/CSPS.o" &
    p1=$!
    "${nvcc_bin}" -O3 -std=c++17 --threads 1 -arch="${arch}" \
      --default-stream per-thread --cudart=static \
      -Xcompiler=-static-libstdc++,-static-libgcc,-pthread \
      "${include_args[@]}" "${gmp_args[@]}" \
      -c csps_baseb.cu -o "${obj_dir}/csps_baseb.o" &
    p2=$!
    wait "$p1" && wait "$p2"
    "${nvcc_bin}" -O3 -std=c++17 -arch="${arch}" \
      --default-stream per-thread --cudart=static \
      -Xcompiler=-static-libstdc++,-static-libgcc,-pthread \
      "${obj_dir}/CSPS.o" "${obj_dir}/csps_baseb.o" "${gmp_lib[@]}" \
      -o "${out_dir}/CSPS_${arch}"
    rm -rf "${obj_dir}"
  ) &
  pids+=($!)
  built+=("${arch}")
done

for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    printf 'Build failed for CSPS_%s\n' "${built[$i]}" >&2
    exit 1
  fi
done
