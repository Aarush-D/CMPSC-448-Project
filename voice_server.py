"""Phase 2: talk to the ordering agent with your voice, in the browser.

Run:   .venv/bin/python voice_server.py
Open:  http://localhost:8000

Flow per turn:
  browser mic -> voice activity detection (in the browser) -> utterance audio over a websocket
  -> Whisper (speech-to-text) -> agent (Ollama/Claude, streamed) -> split into sentences
  -> Kokoro (text-to-speech) per sentence -> audio back to the browser, playing while the rest
     is still being generated.
If the customer starts talking while the AI is speaking, the browser pauses the AI; if it was
real speech the AI's reply is cut off and the new utterance is handled.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from order_agent.agent import ACKS, Ack, make_agent  # noqa: E402
from order_agent.store import NEXT_STATUS, STATUSES, OrderStore  # noqa: E402
from voice.stt import SpeechToText  # noqa: E402
from voice.tts import SentenceChunker, TextToSpeech  # noqa: E402

WEB_DIR = Path(__file__).resolve().parent / "web"
PORT = int(os.environ.get("PORT", "8000"))

models: dict = {}


class Dashboard:
    """Pushes submitted orders and live (still-talking) carts to every open dashboard."""

    def __init__(self):
        self.store = OrderStore()
        self.clients: set[WebSocket] = set()
        self.live: dict[int, dict] = {}  # carts of customers who are still ordering

    async def broadcast(self, **msg):
        text = json.dumps(msg)
        for ws in list(self.clients):
            try:
                await ws.send_text(text)
            except Exception:
                self.clients.discard(ws)

    async def check_orders(self):
        """Look for new or changed order files and push them."""
        changed, removed = await asyncio.to_thread(self.store.refresh)
        for record in changed:
            await self.broadcast(type="order", order=record)
        for order_id in removed:
            await self.broadcast(type="order_removed", order_id=order_id)

    async def watch(self):
        # Orders from this server are pushed right away; this also catches chat.py and edits on disk.
        while True:
            await self.check_orders()
            await asyncio.sleep(1)

    async def set_live(self, key: int, cart: dict | None):
        if cart is None:
            if self.live.pop(key, None) is not None:
                await self.broadcast(type="live_done", id=key)
            return
        self.live[key] = cart
        await self.broadcast(type="live", cart=cart)


dashboard = Dashboard()


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading speech-to-text ...", flush=True)
    models["stt"] = SpeechToText()
    await asyncio.to_thread(models["stt"].warm_up)
    print("Loading voice ...", flush=True)
    models["tts"] = TextToSpeech()
    await asyncio.to_thread(models["tts"].synthesize, "Hi there.")
    from order_agent.menu import Menu
    for line in ACKS + Menu().greetings:  # pre-make greetings and quick acks so they play instantly
        await asyncio.to_thread(models["tts"].cached, line)
    print("Warming up the AI model ...", flush=True)
    await asyncio.to_thread(lambda: list(make_agent().respond("hi")))
    dashboard.store.refresh()
    watcher = asyncio.create_task(dashboard.watch())
    print(f"Ready: open http://localhost:{PORT}  (order dashboard: http://localhost:{PORT}/dashboard)", flush=True)
    yield
    watcher.cancel()


app = FastAPI(lifespan=lifespan)


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/dashboard")
async def dashboard_page():
    return FileResponse(WEB_DIR / "dashboard.html")


class StatusChange(BaseModel):
    status: str | None = None  # omit to move the order to its next step


@app.post("/api/orders/{order_id}/status")
async def change_status(order_id: str, change: StatusChange):
    try:
        current = next(o for o in dashboard.store.all() if o["order_id"] == order_id)
    except StopIteration:
        raise HTTPException(404, "No such order")
    status = change.status or NEXT_STATUS.get(current["status"])
    if status not in STATUSES:
        raise HTTPException(400, f"Status must be one of {STATUSES}")
    record = await asyncio.to_thread(dashboard.store.set_status, order_id, status)
    await dashboard.broadcast(type="order", order=record)
    return record


@app.websocket("/ws/dashboard")
async def dashboard_ws(ws: WebSocket):
    await ws.accept()
    await ws.send_text(json.dumps({"type": "snapshot", "orders": dashboard.store.all(),
                                   "live": list(dashboard.live.values()), "server_time": time.time()}))
    dashboard.clients.add(ws)
    try:
        while True:
            await ws.receive_text()  # nothing to read; just keep the socket open
    except WebSocketDisconnect:
        pass
    finally:
        dashboard.clients.discard(ws)


class Session:
    """One customer conversation over one websocket."""

    _count = 0

    def __init__(self, ws: WebSocket):
        Session._count += 1
        self.key = Session._count  # shown on the dashboard as "Customer 3" until they give a name
        self.ws = ws
        self.agent = make_agent()
        self.turn_id = 0
        self.cancel = threading.Event()
        self.task: asyncio.Task | None = None
        self.started = time.time()
        self.last_heard = ""
        self.state = "listening"
        self.closed = False

    async def publish(self, state: str | None = None):
        """Show this customer's cart, still being ordered, on the dashboard."""
        if self.closed:
            return  # the customer left; a reply still finishing must not bring their cart back
        if state:
            self.state = state
        if self.agent.order.submitted:
            await dashboard.set_live(self.key, None)
            await dashboard.check_orders()  # the new order shows up right away
            return
        await dashboard.set_live(self.key, {
            "id": self.key, "started": self.started, "state": self.state,
            "last_heard": self.last_heard, **self.agent.order.summary(),
            "items": [asdict(line) for line in self.agent.order.lines],
        })

    async def close(self):
        if self.closed:
            return
        self.closed = True
        await dashboard.set_live(self.key, None)
        await asyncio.to_thread(self.agent.save_conversation)

    async def send(self, **msg):
        await self.ws.send_text(json.dumps(msg))

    async def stop_turn(self):
        """Cut off whatever the AI is saying/generating and wait until it has stopped."""
        if self.task and not self.task.done():
            self.cancel.set()
            await self.task
        self.cancel = threading.Event()

    async def start_turn(self, customer_text: str | None, t_heard: float):
        await self.stop_turn()
        self.turn_id += 1
        self.task = asyncio.create_task(self._run_turn(self.turn_id, customer_text, t_heard, self.cancel))

    async def _run_turn(self, turn: int, customer_text: str | None, t_heard: float, cancel: threading.Event):
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        tts: TextToSpeech = models["tts"]

        def put(item):
            loop.call_soon_threadsafe(queue.put_nowait, item)

        def work():
            """Runs in a thread: stream the reply, speak it sentence by sentence."""
            spoken: list[str] = []
            gen = self.agent.greet() if customer_text is None else self.agent.respond(customer_text)
            chunker = SentenceChunker()
            try:
                for text in gen:
                    if cancel.is_set():
                        break
                    if isinstance(text, Ack):  # "Got it." while the order updates: pre-made audio
                        audio, sr = tts.cached(str(text))
                        spoken.append(str(text))
                        put(("say", str(text), audio, sr))
                        chunker.started = True  # the ack covers the wait, so speak whole sentences after it
                        continue
                    for sentence in chunker.feed(text):
                        if cancel.is_set():
                            break
                        audio, sr = tts.synthesize(sentence)
                        spoken.append(sentence)
                        put(("say", sentence, audio, sr))
                if not cancel.is_set():
                    for sentence in chunker.flush():
                        audio, sr = tts.synthesize(sentence)
                        spoken.append(sentence)
                        put(("say", sentence, audio, sr))
            except Exception as e:  # keep the call alive and tell the customer something sensible
                put(("error", str(e)))
            finally:
                gen.close()
                if cancel.is_set():
                    self.agent.note_interrupted(" ".join(spoken))
                put(("done",))

        await self.send(type="turn_start", turn=turn)
        fut = loop.run_in_executor(None, work)
        first_audio = None
        while True:
            item = await queue.get()
            if item[0] == "done":
                break
            if item[0] == "error":
                print("turn error:", item[1], flush=True)
                await self.send(type="error", text="Something went wrong on my end. Check the server log.")
                continue
            _, sentence, audio, sr = item
            if cancel.is_set():
                continue
            if first_audio is None:
                first_audio = time.perf_counter()
                first_ms = round((first_audio - t_heard) * 1000)
                if customer_text is not None:  # the greeting is pre-made audio; don't count it
                    self.agent.log.add("timing", first_audio_ms=first_ms)
                await self.send(type="metrics", first_audio_ms=first_ms)
            pcm16 = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
            await self.send(type="ai_text", turn=turn, text=sentence)
            await self.send(type="audio", turn=turn, sr=sr)
            await self.ws.send_bytes(pcm16)
            await self.send(type="order", **self.agent.order.summary())
            await self.publish("speaking")
        await fut
        await self.send(type="order", **self.agent.order.summary(),
                        submitted=self.agent.order.submitted)
        await self.send(type="turn_done", turn=turn, interrupted=cancel.is_set())
        await self.publish("listening")
        await asyncio.to_thread(self.agent.save_conversation)  # after every turn, so nothing is lost


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    session = Session(ws)
    stt: SpeechToText = models["stt"]
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                # One finished utterance: float32 mono, 16 kHz, from the browser's voice detector.
                t_heard = time.perf_counter()
                audio = np.frombuffer(msg["bytes"], dtype=np.float32)
                text = await asyncio.to_thread(stt.transcribe, audio)
                stt_ms = round((time.perf_counter() - t_heard) * 1000)
                if not text:
                    session.agent.log.add("ignored_noise", stt_ms=stt_ms)
                    await session.send(type="ignored", stt_ms=stt_ms)
                    continue
                await session.send(type="user_text", text=text, stt_ms=stt_ms)
                session.agent.log.add("timing", stt_ms=stt_ms)
                session.last_heard = text
                await session.publish("thinking")
                await session.start_turn(text, t_heard)
                continue
            data = json.loads(msg.get("text") or "{}")
            if data.get("type") == "start":
                await session.publish("speaking")
                await session.start_turn(None, time.perf_counter())
            elif data.get("type") == "interrupt":
                await session.stop_turn()
            elif data.get("type") == "reset":
                await session.stop_turn()
                await session.close()
                session = Session(ws)
                await session.send(type="order", **session.agent.order.summary())
    except WebSocketDisconnect:
        pass
    finally:
        session.cancel.set()
        await session.close()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=PORT)
