"""Talk to the Firefly project's local Lc0 executable over UCI."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys


def load_chess_library() -> None:
    """Make only the pure-Python chess package available to the system Python."""
    location = os.environ.get("FIREFLY_CHESS_PACKAGE")
    if not location:
        return
    init = Path(location)
    spec = importlib.util.spec_from_file_location(
        "chess", init, submodule_search_locations=[str(init.parent)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["chess"] = module
    spec.loader.exec_module(module)


load_chess_library()

import chess
import chess.engine


class Opponent:
    def __init__(self, project: Path, think_time: float = 3.0):
        self.project = project
        self.think_time = think_time
        self.engine: chess.engine.SimpleEngine | None = None

    def play(self, board: chess.Board, game_id: int) -> chess.Move:
        try:
            if self.engine is None:
                binary = self.project / "lc0" / "build" / "release" / "lc0"
                weights = self.project / "t1-256x10.rknn"
                if not weights.is_file():
                    raise FileNotFoundError(weights)
                self.engine = chess.engine.SimpleEngine.popen_uci(
                    [str(binary), "--backend=rknn", f"--weights={weights}", "--preload"],
                    cwd=self.project,
                    timeout=12.0,
                )
                self.engine.configure({"Threads": 1, "MinibatchSize": 1, "TaskWorkers": 0})

            result = self.engine.play(
                board, chess.engine.Limit(time=self.think_time), game=game_id
            )
            if result.move is None or result.move not in board.legal_moves:
                raise chess.engine.EngineError(f"Lc0 returned an illegal move: {result.move}")
            return result.move
        except (OSError, TimeoutError, chess.engine.EngineError):
            self.close()
            raise

    def close(self) -> None:
        if self.engine is not None:
            self.engine.close()
            self.engine = None
