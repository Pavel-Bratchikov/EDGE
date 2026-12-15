"""Play chess with the local RKNN model from the Firefly desktop."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from math import tau
import os
from pathlib import Path
import subprocess
import sys

import gi

gi.require_version("Gdk", "3.0")
gi.require_version("Gtk", "3.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Gdk, GLib, Gtk, Pango, PangoCairo

from opponent import Opponent

import chess
import chess.engine


THEME = b"""
window, dialog { background-color: #192320; color: #f5f0e2; }
.title { color: #f5f0e2; font-size: 30px; font-weight: bold; }
.muted { color: #bdc8b7; font-size: 13px; }
.sidebar { background-color: #24312b; border-radius: 12px; }
.status { color: #f5f0e2; font-size: 20px; font-weight: bold; }
.section-label { color: #bdc8b7; font-size: 13px; font-weight: bold; }
.moves, .moves text { background-color: #1c2822; color: #f5f0e2; }
.action { background: #19251f; color: #f5f0e2; border: 1px solid #49584c;
          border-radius: 7px; padding: 6px 11px; font-weight: bold; box-shadow: none; }
.action:hover, .action:focus { background: #36493b; border-color: #d5b875; }
.action:disabled { background: #222e27; color: #9caa9c; border-color: #3a493e; }
.action.selected { background: #d5b875; color: #222a23; border-color: #d5b875; }
.action.selected:hover, .action.selected:focus { background: #e6ca8e; }
"""
PIECES = {
    chess.KING: "♚", chess.QUEEN: "♛", chess.ROOK: "♜",
    chess.BISHOP: "♝", chess.KNIGHT: "♞", chess.PAWN: "♟",
}
PIECE_NAMES = {
    chess.QUEEN: "Ферзь", chess.ROOK: "Ладья",
    chess.BISHOP: "Слон", chess.KNIGHT: "Конь",
}
KEY_DIRECTIONS = {"Left": (-1, 0), "Right": (1, 0), "Up": (0, -1), "Down": (0, 1)}


def label(text, style):
    widget = Gtk.Label(label=text, xalign=0)
    widget.get_style_context().add_class(style)
    return widget


def button(text, callback):
    widget = Gtk.Button(label=text)
    widget.get_style_context().add_class("action")
    widget.connect("clicked", lambda _button: callback())
    return widget


def color(context, value):
    rgb = int(value, 16)
    context.set_source_rgb((rgb >> 16) / 255, ((rgb >> 8) & 255) / 255, (rgb & 255) / 255)


def rectangle(context, x, y, width, height, fill):
    color(context, fill)
    context.rectangle(x, y, width, height)
    context.fill()


def board_text(context, x, y, text, pixels, fill, outline=None):
    layout = PangoCairo.create_layout(context)
    font = Pango.FontDescription("DejaVu Sans")
    font.set_absolute_size(pixels * Pango.SCALE)
    layout.set_font_description(font)
    layout.set_text(text, -1)
    ink, _logical = layout.get_pixel_extents()
    context.move_to(x - ink.x - ink.width / 2, y - ink.y - ink.height / 2)
    if outline:
        PangoCairo.layout_path(context, layout)
        color(context, outline)
        context.set_line_width(1.8)
        context.stroke_preserve()
        color(context, fill)
        context.fill()
    else:
        color(context, fill)
        PangoCairo.show_layout(context, layout)


class ChessWindow:
    def __init__(self, opponent: Opponent):
        self.opponent = opponent
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lc0")
        self.pending: Future[chess.Move] | None = None
        self.board = chess.Board()
        self.human = chess.WHITE
        self.game_id = 1
        self.selected = None
        self.keyboard_square = None
        self.press = None
        self.drag_point = None
        self.promotion = None
        self.engine_error = False
        self.claimed_draw = False
        self.closing = False
        self.x0 = self.y0 = self.cell = 0.0

        self.window = Gtk.Window(title="Шахматы · Leela Chess Zero")
        screen = self.window.get_screen()
        display = self.window.get_display()
        monitor = display.get_primary_monitor() or display.get_monitor(0)
        geometry = monitor.get_geometry()
        self.window.set_default_size(min(1120, geometry.width - 48),
                                     min(810, geometry.height - 90))
        self.window.set_size_request(630, 440)
        self.window.connect("delete-event", self.close)
        self.window.connect("destroy", self.quit_main_loop)

        provider = Gtk.CssProvider()
        provider.load_from_data(THEME)
        Gtk.StyleContext.add_provider_for_screen(
            screen, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
        )
        self.window.connect("destroy", lambda _window: Gtk.StyleContext.remove_provider_for_screen(
            screen, provider
        ))

        frame = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8, margin=18)
        self.window.add(frame)
        header = Gtk.Box(spacing=10)
        header.pack_start(label("Шахматы", "title"), False, False, 0)
        header.pack_end(label("Leela Chess Zero · игра на Firefly", "muted"), False, False, 0)
        frame.pack_start(header, False, False, 0)
        content = Gtk.Box(spacing=14)
        frame.pack_start(content, True, True, 0)

        self.canvas = Gtk.DrawingArea(can_focus=True)
        self.canvas.connect("draw", self.draw_board)
        for signal, callback in (
            ("button-press-event", self.press_square), ("motion-notify-event", self.drag_piece),
            ("button-release-event", self.release_square), ("key-press-event", self.board_key),
            ("focus-in-event", self.focus_changed), ("focus-out-event", self.focus_changed),
        ):
            self.canvas.connect(signal, callback)
        self.canvas.add_events(Gdk.EventMask.BUTTON_PRESS_MASK | Gdk.EventMask.BUTTON_RELEASE_MASK
                               | Gdk.EventMask.BUTTON1_MOTION_MASK)
        content.pack_start(self.canvas, True, True, 0)

        card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        card.get_style_context().add_class("sidebar")
        card.set_size_request(268, -1)
        content.pack_end(card, False, False, 0)
        sidebar = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=9, margin=14)
        card.pack_start(sidebar, True, True, 0)
        self.status = label("", "status")
        self.detail = label("", "muted")
        for item in (self.status, self.detail):
            item.set_line_wrap(True)
            item.set_max_width_chars(28)
            sidebar.pack_start(item, False, False, 0)
        self.retry_button = button("Повторить ход Lc0", self.request_engine_move)
        self.draw_button = button("Заявить ничью", self.claim_draw)
        for control in (self.retry_button, self.draw_button):
            control.set_no_show_all(True)
            sidebar.pack_start(control, False, False, 0)

        sidebar.pack_start(label("История ходов", "section-label"), False, False, 0)
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_min_content_height(60)
        self.history = Gtk.TextView(editable=False, cursor_visible=False, monospace=True)
        self.history.get_style_context().add_class("moves")
        self.history.set_left_margin(12)
        self.history.set_top_margin(9)
        self.history.set_pixels_below_lines(4)
        scroll.add(self.history)
        sidebar.pack_start(scroll, True, True, 0)

        sidebar.pack_start(label("Новая партия", "section-label"), False, False, 0)
        sides = Gtk.Box(spacing=7, homogeneous=True)
        self.white_button = button("За белых", lambda: self.new_game(chess.WHITE))
        self.black_button = button("За чёрных", lambda: self.new_game(chess.BLACK))
        sides.pack_start(self.white_button, True, True, 0)
        sides.pack_start(self.black_button, True, True, 0)
        sidebar.pack_start(sides, False, False, 0)

        self.refresh()
        self.window.show_all()
        GLib.timeout_add(70, self.poll_engine)

    def indices(self, square):
        file, rank = chess.square_file(square), chess.square_rank(square)
        return (file, 7 - rank) if self.human else (7 - file, rank)

    def square_at(self, column, row):
        return chess.square(column, 7 - row) if self.human else chess.square(7 - column, row)

    def square_at_point(self, x, y):
        if not self.cell:
            return None
        column, row = int((x - self.x0) // self.cell), int((y - self.y0) // self.cell)
        return self.square_at(column, row) if 0 <= column < 8 and 0 <= row < 8 else None

    def draw_piece(self, context, x, y, piece):
        fill, outline = ("fff6df", "484335") if piece.color else ("202923", "e0dbbe")
        board_text(context, x, y, PIECES[piece.piece_type], self.cell * 0.78, fill, outline)

    def draw_board(self, canvas, context):
        width, height = canvas.get_allocated_width(), canvas.get_allocated_height()
        size = min(width, height) - 46
        if size < 8:
            return False
        self.cell = size / 8
        x, y = self.x0, self.y0 = (width - size) / 2, (height - size) / 2
        rectangle(context, x - 22, y - 21, size + 44, size + 43, "24312b")
        last = self.board.peek() if self.board.move_stack else None
        check = self.board.king(self.board.turn) if self.board.is_check() else None
        targets = {move.to_square for move in self.board.legal_moves
                   if move.from_square == self.selected}
        for row in range(8):
            for column in range(8):
                square = self.square_at(column, row)
                left, top = x + column * self.cell, y + row * self.cell
                cx, cy = left + self.cell / 2, top + self.cell / 2
                shade = "82956f" if (row + column) % 2 else "e7dcc1"
                if last and square in (last.from_square, last.to_square):
                    shade = "b8ac6a"
                if square == check:
                    shade = "c87764"
                if square == self.selected:
                    shade = "d6b66e"
                rectangle(context, left, top, self.cell, self.cell, shade)
                if self.keyboard_square == square and canvas.has_focus():
                    color(context, "4a3c21")
                    context.set_line_width(2)
                    context.set_dash([4, 3])
                    context.rectangle(left + 2, top + 2, self.cell - 4, self.cell - 4)
                    context.stroke()
                    context.set_dash([])
                piece = self.board.piece_at(square)
                if piece and not (self.drag_point and square == self.selected):
                    self.draw_piece(context, cx, cy, piece)
                if square in targets:
                    color(context, "4b5c42")
                    radius = self.cell * (0.42 if piece else 0.10)
                    context.arc(cx, cy, radius, 0, tau)
                    if piece:
                        context.set_line_width(2)
                        context.stroke()
                    else:
                        context.fill()
        for index in range(8):
            file = chess.square_file(self.square_at(index, 7))
            rank = chess.square_rank(self.square_at(0, index))
            board_text(context, x + (index + 0.5) * self.cell, y + size + 11,
                       chess.FILE_NAMES[file], 12, "bdc8b7")
            board_text(context, x - 11, y + (index + 0.5) * self.cell,
                       chess.RANK_NAMES[rank], 12, "bdc8b7")
        if self.drag_point and self.selected is not None:
            piece = self.board.piece_at(self.selected)
            if piece:
                self.draw_piece(context, *self.drag_point, piece)
        return False

    def focus_changed(self, *_args):
        self.canvas.queue_draw()
        return False

    def human_turn(self):
        return (not self.closing and not self.claimed_draw and self.promotion is None
                and self.board.turn == self.human and not self.board.is_game_over())

    def press_square(self, _canvas, event):
        if event.button != 1:
            return False
        self.canvas.grab_focus()
        self.keyboard_square = None
        square = self.square_at_point(event.x, event.y)
        self.press = square, event.x, event.y
        self.canvas.queue_draw()
        return True

    def drag_piece(self, _canvas, event):
        if not self.press or not self.human_turn():
            return False
        source, x, y = self.press
        if source is not None and self.board.color_at(source) == self.human:
            if self.drag_point or abs(event.x - x) + abs(event.y - y) >= 6:
                self.selected = source
                self.drag_point = event.x, event.y
                self.canvas.queue_draw()
        return True

    def release_square(self, _canvas, event):
        if event.button != 1 or not self.press:
            return False
        destination = self.square_at_point(event.x, event.y)
        dragging = self.drag_point is not None
        self.press = self.drag_point = None
        if dragging:
            if destination is not None:
                self.try_move(destination)
        else:
            self.select_square(destination)
        self.canvas.queue_draw()
        return True

    def board_key(self, _canvas, event):
        key = Gdk.keyval_name(event.keyval)
        if key in KEY_DIRECTIONS:
            square = self.keyboard_square if self.keyboard_square is not None else self.selected
            column, row = self.indices(square) if square is not None else (4, 6)
            dx, dy = KEY_DIRECTIONS[key]
            self.keyboard_square = self.square_at(min(7, max(0, column + dx)),
                                                 min(7, max(0, row + dy)))
        elif key in ("Return", "KP_Enter", "space") and self.keyboard_square is not None:
            self.select_square(self.keyboard_square)
        elif key == "Escape":
            self.clear_selection()
        else:
            return False
        self.canvas.queue_draw()
        return True

    def clear_selection(self):
        self.selected = self.press = self.drag_point = None
        self.canvas.queue_draw()

    def select_square(self, square):
        if not self.human_turn():
            return
        if square is None or square == self.selected:
            self.selected = None
        elif self.board.color_at(square) == self.human:
            self.selected = square
        else:
            self.try_move(square)

    def try_move(self, destination):
        if self.selected is None or not self.human_turn():
            return
        moves = [move for move in self.board.legal_moves
                 if move.from_square == self.selected and move.to_square == destination]
        if len(moves) == 1:
            self.play_human(moves[0])
        elif moves:
            self.show_promotion(moves)

    def show_promotion(self, moves):
        dialog = self.promotion = Gtk.Dialog(title="Превращение пешки",
                                             transient_for=self.window, modal=True)
        dialog.add_button("Отмена", Gtk.ResponseType.CANCEL)
        choices = {move.promotion: move for move in moves}
        for kind, name in PIECE_NAMES.items():
            if kind in choices:
                dialog.add_button(name, kind).get_style_context().add_class("action")
        dialog.set_default_response(chess.QUEEN)
        note = label("Выбери фигуру", "status")
        note.set_margin_start(15)
        note.set_margin_top(12)
        note.set_margin_bottom(10)
        dialog.get_content_area().add(note)

        def finish(_dialog, response):
            self.promotion = None
            dialog.destroy()
            self.canvas.grab_focus()
            if response in choices:
                self.play_human(choices[response])

        dialog.connect("response", finish)
        dialog.show_all()

    def play_human(self, move):
        self.board.push(move)
        self.selected = None
        self.request_engine_move()

    def request_engine_move(self):
        self.engine_error = False
        if not self.closing and self.board.turn != self.human and not self.board.is_game_over():
            self.pending = self.worker.submit(self.opponent.play, self.board.copy(), self.game_id)
        self.refresh()

    def poll_engine(self):
        if self.closing:
            return False
        if self.pending is not None and self.pending.done():
            future, self.pending = self.pending, None
            try:
                self.board.push(future.result())
            except (OSError, TimeoutError, chess.engine.EngineError) as error:
                self.engine_error = True
                print(f"Lc0: {error}", file=sys.stderr)
            self.refresh()
        return True

    def cancel_move(self):
        if self.pending is not None:
            self.pending.cancel()
            self.pending = None

    def new_game(self, color):
        self.cancel_move()
        self.game_id += 1
        self.human = color
        self.board.reset()
        self.claimed_draw = False
        self.keyboard_square = None
        self.clear_selection()
        self.request_engine_move()

    def claim_draw(self):
        if self.human_turn() and self.board.can_claim_draw():
            self.claimed_draw = True
            self.clear_selection()
            self.refresh()

    def refresh(self):
        outcome = self.board.outcome()
        detail = "Ты играешь белыми" if self.human else "Ты играешь чёрными"
        if self.claimed_draw:
            status, detail = "Ничья", "Ничья заявлена по правилам."
        elif outcome is not None:
            if outcome.winner is not None:
                status = "Ты победил" if outcome.winner == self.human else "Lc0 победил"
                detail = "Мат."
            else:
                status = "Ничья"
                detail = {
                    chess.Termination.STALEMATE: "Пат.",
                    chess.Termination.INSUFFICIENT_MATERIAL: "Недостаточно фигур для мата.",
                    chess.Termination.SEVENTYFIVE_MOVES: "Правило 75 ходов.",
                    chess.Termination.FIVEFOLD_REPETITION: "Пятикратное повторение позиции.",
                }.get(outcome.termination, "Партия завершена.")
        elif self.engine_error:
            status, detail = "Ошибка Lc0", "Попробуй повторить ход. Подробности в терминале."
        elif self.board.turn != self.human:
            status = "Lc0 думает…"
        else:
            status = "Шах. Твой ход" if self.board.is_check() else "Твой ход"
        self.status.set_text(status)
        self.detail.set_text(detail)
        for piece_color, control in ((chess.WHITE, self.white_button), (chess.BLACK, self.black_button)):
            style = control.get_style_context()
            if piece_color == self.human:
                style.add_class("selected")
            else:
                style.remove_class("selected")
        self.retry_button.set_visible(self.engine_error)
        self.draw_button.set_visible(self.human_turn() and self.board.can_claim_draw())
        self.update_history()
        self.canvas.queue_draw()

    def update_history(self):
        replay = self.board.root()
        rows = []
        for move in self.board.move_stack:
            san = replay.san(move)
            if replay.turn == chess.WHITE:
                rows.append(f"{replay.fullmove_number:>3}.  {san:<8}")
            elif rows:
                rows[-1] += san
            else:
                rows.append(f"{replay.fullmove_number:>3}.  {'…':<8}{san}")
            replay.push(move)
        buffer = self.history.get_buffer()
        buffer.set_text("\n".join(rows))
        self.history.scroll_to_iter(buffer.get_end_iter(), 0, False, 0, 0)

    def close(self, *_args):
        if self.closing:
            return True
        self.closing = True
        self.cancel_move()
        if self.promotion is not None:
            self.promotion.destroy()
            self.promotion = None
        self.window.hide()
        finished = self.worker.submit(self.opponent.close)

        def exit_when_closed():
            if not finished.done():
                return True
            self.worker.shutdown(wait=False)
            self.window.destroy()
            return False

        GLib.timeout_add(40, exit_when_closed)
        return True

    @staticmethod
    def quit_main_loop(_window):
        if Gtk.main_level():
            Gtk.main_quit()


def main():
    if not Gtk.init_check()[0]:
        raise SystemExit("Открой терминал на рабочем столе Firefly и запусти приложение там.")
    folder = Path(__file__).resolve().parent
    try:
        joystick = subprocess.Popen(
            [sys.executable, "-B", str(folder / "joystick.py"), "--parent", str(os.getpid())],
            stdin=subprocess.DEVNULL,
        )
    except OSError as error:
        print(f"Джойстик: {error}", file=sys.stderr)
        joystick = None
    try:
        ChessWindow(Opponent(folder.parent))
        Gtk.main()
    finally:
        if joystick is not None:
            joystick.terminate()
            joystick.wait()


if __name__ == "__main__":
    main()
