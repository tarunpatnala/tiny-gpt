---
name: verify
description: Start the real tiny-gpt API and send it requests. Use after changing anything the server runs.
---

The trained weights are not in the repository, so a fresh clone runs the real server with
the stand-in model in `stub.py`. It proves the API works, not that the model is good.

Start the server in the background:

```bash
uv run uvicorn --factory --app-dir .claude/skills/verify stub:app --port 8762 --no-access-log
```

If `artifacts/bundle/manifest.json` exists, use `make serve` instead: that is the real model.

Then check each of these and show the output:

```bash
curl -s 127.0.0.1:8762/healthz
curl -sN 127.0.0.1:8762/stories -H 'content-type: application/json' \
  -d '{"prompt": "Hi", "max_tokens": 8, "seed": 1}'
curl -s -o /dev/null -w '%{http_code}\n' 127.0.0.1:8762/stories \
  -H 'content-type: application/json' -d '{"prompt": " "}'
```

- Health answers 200.
- The story ends with `data: [DONE]`, and the same seed gives the same story twice. The
  stand-in's text is nonsense.
- The blank prompt answers 422.

Stop the server when you are done. Do not run `make train` to verify a change: it is slow.
Model changes need `make evaluate`, which only works after training, so say if you could not
run it.
