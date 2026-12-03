#!/usr/bin/env bash
set -euo pipefail

# Usage: bash collect_solver_only_tsv.sh [source_directory] [new_output_directory]
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_DIR="${1:-$SCRIPT_DIR/../eval_results_solver_only}"
SOURCE_DIR="${SOURCE_DIR%/}"
OUTPUT_DIR="${2:-${SOURCE_DIR}_tsv}"

if [[ ! -d "$SOURCE_DIR" ]]; then
    printf 'Source directory does not exist: %s\n' "$SOURCE_DIR" >&2
    exit 1
fi

files=()
missing=0
for directory in "$SOURCE_DIR"/*/; do
    [[ -d "$directory" ]] || continue
    name="${directory%/}"
    name="${name##*/}"
    file="${directory}${name}.tsv"
    if [[ -f "$file" ]]; then
        files+=("$file")
    else
        printf 'Missing, skipped: %s\n' "$file" >&2
        missing=$((missing + 1))
    fi
done

if [[ ${#files[@]} -eq 0 ]]; then
    printf 'No matching TSV files found.\n' >&2
    exit 1
fi

if [[ -e "$OUTPUT_DIR" || -L "$OUTPUT_DIR" ]]; then
    printf 'Output already exists; choose a new directory: %s\n' "$OUTPUT_DIR" >&2
    exit 1
fi

mkdir -- "$OUTPUT_DIR"
for file in "${files[@]}"; do
    cp -p -- "$file" "$OUTPUT_DIR/"
done

printf 'Copied %s TSV files to: %s\n' "${#files[@]}" "$OUTPUT_DIR"
printf 'Directories missing their matching TSV: %s\n' "$missing"

