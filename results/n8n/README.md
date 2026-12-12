# n8n run, 2026-12-12

[n8n/aigc_pipeline.json](../../n8n/aigc_pipeline.json) imported into n8n 1.123.100 and run against the API on one laptop.
Models were mocked (`AIGC_BACKEND=mock`); what was tested is the workflow, not the pictures.

Setup:

```
python scripts/make_n8n.py --api http://127.0.0.1:8000 --out flow.json   # Docker setups keep host.docker.internal
n8n import:credentials --input=cred.json     # Header Auth "AIGC API key": X-API-Key = a key with the service role
n8n import:workflow --input=flow.json
n8n update:workflow --id=<id> --active=true
AIGC_BACKEND=mock AIGC_API_KEYS="n8n:service:<key>" uvicorn aigc.api:app --port 8000
```

Every HTTP step sent the key; without it the API answers 401.

| Run | What the person chose in the n8n form | Steps the API received, in order | End state |
|---|---|---|---|
| 1 | approve | start, generate, check, decision, export | `EXPORTED`, watermarked and signed |
| 2 | request changes, then reject | start, generate, check, decision, revise, generate, check, decision | `REJECTED` after 2 attempts |

- The audit log records the person from the form (`by`) with the note `[via n8n] ...`, because n8n uses a
  `service` key: the key names the caller, the form names the approver.
- A Turkish brief with ğ, ı, ş went through unchanged.
- The approval form was answered with an HTTP POST of the form fields to n8n's `/form-waiting/<execution>`
  address. In the app's own browser pane the form's Submit button kept spinning and sent nothing; this was not
  looked into.

Not tested: n8n in Docker with `host.docker.internal`, real models behind n8n, several runs at once.
