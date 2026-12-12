"""Writes n8n/aigc_pipeline.json. n8n drives the steps; the Python state machine enforces the rules.

    python scripts/make_n8n.py                                   # API at host.docker.internal:8000
    python scripts/make_n8n.py --api http://127.0.0.1:8000 --out /tmp/flow.json

Every HTTP step sends X-API-Key from an n8n "Header Auth" credential named "AIGC API key".
Give it a key with the `service` role: n8n then passes on the approver's name from the form.
"""
import argparse
import json
import uuid
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--api", default="http://host.docker.internal:8000")
ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "n8n" / "aigc_pipeline.json")
args = ap.parse_args()
OUT, API = args.out, args.api.rstrip("/")
KEY = {"httpHeaderAuth": {"id": "aigcApiKey0001", "name": "AIGC API key"}}
nodes, links = [], {}


def add(name, kind, version, x, y, params, **extra):
    nodes.append({"id": str(uuid.uuid5(uuid.NAMESPACE_URL, name)), "name": name,
                  "type": f"n8n-nodes-base.{kind}", "typeVersion": version,
                  "position": [x, y], "parameters": params, **extra})


def link(source, target, branch=0):
    main = links.setdefault(source, {"main": []})["main"]
    while len(main) <= branch:
        main.append([])
    main[branch].append({"node": target, "type": "main", "index": 0})


def call(name, x, y, path, body=None):
    params = {"method": "POST", "url": f"={API}{path}", "authentication": "genericCredentialType",
              "genericAuthType": "httpHeaderAuth", "options": {"timeout": 900000}}
    if body:
        params |= {"sendBody": True, "specifyBody": "json", "jsonBody": body}
    add(name, "httpRequest", 4.2, x, y, params, credentials=KEY)


def is_state(name, x, y, state):
    add(name, "if", 2.2, x, y, {"conditions": {
        "options": {"caseSensitive": True, "leftValue": "", "typeValidation": "strict", "version": 2},
        "combinator": "and",
        "conditions": [{"id": str(uuid.uuid5(uuid.NAMESPACE_URL, name + "c")), "leftValue": "={{ $json.state }}",
                        "rightValue": state, "operator": {"type": "string", "operation": "equals"}}]}, "options": {}})


RUN = "{{ $json.run_id }}"
add("Brief webhook", "webhook", 2, 0, 0, {"httpMethod": "POST", "path": "aigc-brief", "responseMode": "onReceived",
                                          "options": {}}, webhookId=str(uuid.uuid5(uuid.NAMESPACE_URL, "hook")))
call("Start run", 220, 0, "/runs",
     "={{ JSON.stringify({ brief: $json.body.brief, requested_by: $json.body.requested_by || 'n8n' }) }}")
is_state("Specified?", 440, 0, "SPECIFIED")
call("Generate", 660, 0, f"/runs/{RUN}/generate")
is_state("Generated?", 880, 0, "GENERATED")
call("VLM check", 1100, 0, f"/runs/{RUN}/check")
is_state("QA passed?", 1320, 0, "AWAITING_APPROVAL")
call("Revise prompt", 1320, 260, f"/runs/{RUN}/revise")
is_state("Retry allowed?", 1100, 260, "SPECIFIED")
add("Prepare approval", "set", 3.4, 1540, 0, {"assignments": {"assignments": [
    {"id": "a1", "name": "run_id", "type": "string", "value": "={{ $json.run_id }}"},
    {"id": "a2", "name": "state", "type": "string", "value": "={{ $json.state }}"},
    {"id": "a3", "name": "attempts", "type": "number", "value": "={{ $json.attempts }}"}]}, "options": {}})
add("Wait for approval", "wait", 1.1, 1760, 0, {
    "resume": "form", "formTitle": "Görsel onayı",
    "formDescription": "=Run {{ $json.run_id }} ({{ $json.state }}). Görsel: runs/{{ $json.run_id }}/",
    "formFields": {"values": [
        {"fieldLabel": "Karar", "fieldType": "dropdown", "requiredField": True,
         "fieldOptions": {"values": [{"option": "approve"}, {"option": "request_changes"}, {"option": "reject"}]}},
        {"fieldLabel": "Ad Soyad", "requiredField": True}, {"fieldLabel": "Not"}]},
    "options": {}}, webhookId=str(uuid.uuid5(uuid.NAMESPACE_URL, "wait")))
call("Record decision", 1980, 0, "/runs/{{ $('Prepare approval').item.json.run_id }}/decision",
     "={{ JSON.stringify({ decision: $json['Karar'], by: $json['Ad Soyad'], note: $json['Not'] || '' }) }}")
is_state("Approved?", 2200, 0, "APPROVED")
call("Export", 2420, 0, f"/runs/{RUN}/export")
is_state("Changes wanted?", 2200, 260, "QA_FAILED")
add("Stopped", "noOp", 1, 1980, 480, {})

for s, t, b in [("Brief webhook", "Start run", 0), ("Start run", "Specified?", 0),
                ("Specified?", "Generate", 0), ("Specified?", "Stopped", 1),
                ("Generate", "Generated?", 0), ("Generated?", "VLM check", 0), ("Generated?", "Stopped", 1),
                ("VLM check", "QA passed?", 0), ("QA passed?", "Prepare approval", 0),
                ("QA passed?", "Revise prompt", 1), ("Revise prompt", "Retry allowed?", 0),
                ("Retry allowed?", "Generate", 0), ("Retry allowed?", "Prepare approval", 1),
                ("Prepare approval", "Wait for approval", 0), ("Wait for approval", "Record decision", 0),
                ("Record decision", "Approved?", 0), ("Approved?", "Export", 0),
                ("Approved?", "Changes wanted?", 1), ("Changes wanted?", "Revise prompt", 0),
                ("Changes wanted?", "Stopped", 1)]:
    link(s, t, b)

OUT.write_text(json.dumps({"name": "AIGC pipeline", "nodes": nodes, "connections": links, "active": False,
                           "settings": {"executionOrder": "v1"}}, ensure_ascii=False, indent=2) + "\n",
               encoding="utf-8")
