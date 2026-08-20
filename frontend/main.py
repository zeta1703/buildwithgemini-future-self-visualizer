"""Minimal FastAPI proxy for a deployed A2A agent (Agent Runtime, agents-cli 1.1.0+).

The browser talks ONLY to this proxy (same origin, no CORS, no GCP creds in the browser).
The proxy authenticates with Application Default Credentials and forwards chat to the
deployed agent over the A2A protocol, returning replies as structured parts:
  * {"kind": "text", "text": ...}  -> chat bubble
  * {"kind": "a2ui", "data": ...}  -> A2UI surface message
"""

import os
import uuid
import google.auth
import google.auth.transport.requests
import httpx
from google.protobuf.json_format import MessageToDict
from a2a.client import ClientConfig, ClientFactory
from a2a.types.a2a_pb2 import SendMessageRequest, Message, Part, Role

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

RESOURCE = os.environ.get(
    "AGENT_ENGINE_RESOURCE_NAME",
    "projects/181566296152/locations/us-east1/reasoningEngines/5928373182921703424",
)
AGENT_DIRECTORY = os.environ.get("AGENT_DIRECTORY", "app")
LOCATION = RESOURCE.split("/locations/")[1].split("/")[0]

A2A_BASE = (
    f"https://{LOCATION}-aiplatform.googleapis.com/reasoningEngines/v1/"
    f"{RESOURCE}/api/a2a/{AGENT_DIRECTORY}"
)

_A2UI_MIME = "application/json+a2ui"

_creds, _ = google.auth.default(
    scopes=["https://www.googleapis.com/auth/cloud-platform"]
)


def _auth_headers() -> dict[str, str]:
    _creds.refresh(google.auth.transport.requests.Request())
    return {
        "Authorization": f"Bearer {_creds.token}",
        "Content-Type": "application/json",
    }


app = FastAPI()


@app.exception_handler(Exception)
async def _json_errors(request: Request, exc: Exception):
    return JSONResponse(
        status_code=200,
        content={
            "parts": [{"kind": "text", "text": f"Error: {type(exc).__name__}: {exc}"}]
        },
    )


_contexts: dict[str, str] = {}


def _extract_pb_parts(parts) -> list[dict]:
    out: list[dict] = []
    for p in parts:
        if getattr(p, "text", None):
            out.append({"kind": "text", "text": p.text})
        elif getattr(p, "data", None) is not None:
            data_dict = MessageToDict(p.data)
            inner_data = data_dict.get("data", data_dict)
            out.append({"kind": "a2ui", "data": inner_data})
    return out


@app.post("/chat")
async def chat(req: Request):
    body = await req.json()
    user_message = body.get("message", "")
    user_id = body.get("user_id") or "web-user"
    parts: list[dict] = []

    async with httpx.AsyncClient(headers=_auth_headers(), timeout=120) as client:
        factory = ClientFactory(ClientConfig(httpx_client=client))
        a2a_client = await factory.create_from_url(A2A_BASE)

        context_id = _contexts.get(user_id)
        msg_kwargs = {
            "message_id": str(uuid.uuid4()),
            "role": Role.ROLE_USER,
            "parts": [Part(text=user_message)],
        }
        if context_id:
            msg_kwargs["context_id"] = context_id

        send_req = SendMessageRequest(message=Message(**msg_kwargs))

        async for event in a2a_client.send_message(send_req):
            if event.HasField("task"):
                if event.task.context_id:
                    _contexts[user_id] = event.task.context_id
            elif event.HasField("status_update"):
                if event.status_update.context_id:
                    _contexts[user_id] = event.status_update.context_id
            elif event.HasField("artifact_update"):
                if getattr(event.artifact_update, "artifact", None):
                    parts.extend(_extract_pb_parts(event.artifact_update.artifact.parts))

    if not parts:
        parts = [{"kind": "text", "text": "(The agent didn't return a reply.)"}]
    return JSONResponse({"parts": parts})


app.mount("/", StaticFiles(directory="static", html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
