# Project Instructions

## Documentation

Every `pub` field in a struct must have a `///` doc comment. Keep them concise but clear.

## Benchmarks

Never run benchmarks (`cargo bench`). The user will run them. Only provide the command.

## Version Control

Commit after each change.

## Math Formatting

Always use Unicode math characters (Δ, Σ, ·, ⊕, subscripts/superscripts like wᵢ, Δᵈ⁻ʰ) instead of LaTeX-style `$...$` or `\Delta` in prose, comments, and summaries. The terminal renders Unicode directly; LaTeX renders as noise.
