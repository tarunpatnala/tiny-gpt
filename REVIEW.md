# Review rules

- A failure that breaks users is Important. Say so.
- Every claim needs a file and line as evidence.
- Skip what CI already checks, lockfiles and generated files.
- Five nits at most.

## What failure means here

- A slot in `serve.py` that is not released, so the API answers 503 until it restarts.
- Test stories leaking into training or checkpoint selection, or a loosened gate in `config.toml`.
- A tokenizer or bundle format change that old bundles can't load, without saying so.
