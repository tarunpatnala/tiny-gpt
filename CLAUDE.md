# tiny-gpt

- Run `bash scripts/check.sh` before calling work done. CI runs the same script, then builds
  the Docker image.
- Don't loosen `[gates]` in `config.toml` to make `make evaluate` pass. The README's results
  rest on those limits.
- Don't tune against the 10,379 test stories. They were held out so the published loss is fair.
- `artifacts/` is ignored and slow to rebuild, so don't delete it.
- The numbers in `reports/` and `docs/explainer.html` come from a real run. Regenerate them, don't
  edit them by hand.
