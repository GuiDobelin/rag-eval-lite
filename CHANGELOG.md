# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-12-05

### Added

- JSONL loader with strict validation, `file:line` errors, binary or graded relevance and
  integer ids.
- Retrieval metrics at any cut-off: hit rate, recall, precision, MRR, MAP and nDCG.
- Faithfulness: share of answer claims supported by the retrieved contexts, graded by Claude
  (`claude-opus-5-5` by default) through the `anthropic` SDK with structured outputs.
- CLI: `rag-eval-lite retrieval` and `rag-eval-lite faithfulness`, with `--json`, stdin input
  and `--min` thresholds that exit 1 for CI gates.
