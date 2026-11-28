"""チューニングの Web UI（FastAPI + 素の HTML/JS）。127.0.0.1 でだけ待ち受ける。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from x3fdev.tune.engine import TuningEngine

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"


class Answer(BaseModel):
    pair_id: str
    choice: Literal["left", "right", "equal", "neither", "skip"]
    rt_ms: int
    display: Literal["side", "ab"] | None = None


def create_app(engine: TuningEngine, server_box: list[uvicorn.Server]) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/state")
    def state() -> dict[str, object]:
        return engine.state()

    @app.get("/api/img/{pair_id}/{side}")
    def image(pair_id: str, side: Literal["left", "right"], view: str = "fit") -> Response:
        pair = engine.current
        if pair is None or pair.pair_id != pair_id:
            raise HTTPException(404, "表示中の組ではありません")
        if view not in ("fit", "crop"):
            raise HTTPException(400, "view は fit か crop です")
        try:
            data = engine.render(pair, side, view)  # type: ignore[arg-type]
        except (ValueError, OSError) as e:
            log.exception("画像の描画に失敗しました")
            raise HTTPException(500, str(e)) from e
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/answer")
    def answer(a: Answer) -> dict[str, object]:
        try:
            engine.answer(a.pair_id, a.choice, a.rt_ms, a.display)
        except ValueError as e:
            raise HTTPException(409, str(e)) from e
        return engine.state()

    @app.post("/api/quit")
    def quit_() -> dict[str, str]:
        engine.stop()
        for s in server_box:
            s.should_exit = True
        return {"status": "bye"}

    return app


def serve(engine: TuningEngine, port: int) -> None:
    box: list[uvicorn.Server] = []
    app = create_app(engine, box)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    box.append(server)
    log.info("ブラウザで http://localhost:%d/ を開いてください（Q で終了）", port)
    try:
        server.run()
    finally:
        engine.stop()
