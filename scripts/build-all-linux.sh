#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "${script_dir}/.." && pwd)"
out_dir="${1:-${repo_dir}/release-assets}"
if (( $# > 0 )); then shift; fi
architectures=("$@")

mkdir -p "${out_dir}"
for tool in GFPS GPRPS GFPPS GFNSV GPRSV_K GPRSV_N GNCWSV GHCWSV GHCWPS CSPS CSSV GFPDIVSV GFPPSV PAPS PAPSV; do
  if (( ${#architectures[@]} > 0 )); then
    "${repo_dir}/${tool}/scripts/build-linux.sh" "${out_dir}" "${architectures[@]}"
  else
    "${repo_dir}/${tool}/scripts/build-linux.sh" "${out_dir}"
  fi
done

# PRPS ships as one unified binary, so it takes no architecture list.
"${repo_dir}/PRPS/scripts/build-linux.sh" "${out_dir}"
