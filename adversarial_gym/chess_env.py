import gym
from gym import spaces
from . import adversarial
from .chess_encoding import get_encoding

import chess
import chess.svg

import numpy as np

from io import BytesIO
import cairosvg
from PIL import Image
import pygame


class ChessActionSpace(adversarial.AdversarialActionSpace):
    def __init__(self, board, encoding="az4672"):
        self.board = board
        self.encoding = get_encoding(encoding)

    @property
    def legal_actions(self):
        return self.encoding.legal_actions(self.board)
    
    @property
    def action_space_size(self):
        return self.encoding.num_actions


class ChessEnv(adversarial.AdversarialEnv):
    """Chess Environment

    `encoding` selects how positions and moves are presented to a model: "az4672" (the original
    4672 actions on real board squares) or "lc0" (1858 actions, board always seen from the side
    to move). See chess_encoding.py.
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, render_mode=None, render_size=512, claim_draw=True, encoding="az4672", **kwargs):
        self.board = chess.Board(chess960=False)
        self.encoding = get_encoding(encoding)

        self.action_space = ChessActionSpace(self.board, self.encoding)
        self.observation_space = spaces.Tuple(spaces=(
            spaces.Box(low=self.encoding.observation_low, high=self.encoding.observation_high, shape=(8, 8), dtype=np.int8),
            spaces.Box(low=np.array([False]),
                       high=np.array([True]), dtype=bool)
        ))

        self.render_size = render_size
        self.claim_draw = claim_draw

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode

        self.clock = None
        self.window = None

    @property
    def current_player(self):
        return self.board.turn

    @property
    def previous_player(self):
        return not self.board.turn

    @property
    def starting_player(self):
        return chess.WHITE

    def get_string_representation(self):
        return self.board.fen()

    def set_string_representation(self, board_string):
        self.board = chess.Board(board_string)
        self.action_space = ChessActionSpace(self.board, self.encoding)
        return self._get_canonical_observation()

    def _get_canonical_observation(self):
        canonical_representation = self.encoding.observation(self.board)
        return canonical_representation, np.array([self.current_player], dtype=bool)

    def _get_info(self):
        info = {
            'castling_rights': self.board.castling_rights,
            'fullmove_number': self.board.fullmove_number,
            'halfmove_clock': self.board.halfmove_clock,
            'promoted': self.board.promoted,
            'ep_square': self.board.ep_square
        }
        return info

    def _do_action(self, action):
        move = self.action_to_move(action)
        self.board.push(move)
    
    def _reset_game(self):
        self.board.reset()

    def _game_result(self):
        result = self.board.result(claim_draw=self.claim_draw)
        winner = (chess.WHITE if result == '1-0' else chess.BLACK if result ==
                '0-1' else -1 if result == '1/2-1/2' else None)
        reward = 1 if winner == chess.WHITE else -1 if winner == chess.BLACK else 0
        return winner, reward

    def _get_frame(self):
        surf = pygame.surfarray.make_surface(self._get_img())
        surf = pygame.transform.flip(surf, False, True)
        return pygame.transform.rotate(surf, -90)

    def _get_img(self):
        out = BytesIO()
        bytestring = chess.svg.board(
            self.board, size=self.render_size).encode('utf-8')
        cairosvg.svg2png(bytestring=bytestring, write_to=out)
        image = Image.open(out)
        image = image.convert('RGB')
        img = np.asarray(image)
        return img   

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()

    def set_board_state(self, canonicial_state):
        canonicial_representation, player = canonicial_state
        state = self.encoding.board_array(np.asarray(canonicial_representation), bool(player))

        piece_map = {}
        for square, piece in enumerate(state.flatten()):
            if piece:
                color = chess.Color(int(np.sign(piece) > 0))
                piece_map[chess.Square(square)] = chess.Piece(
                    chess.PieceType(abs(piece)), color)

        self.board.set_piece_map(piece_map)

    def action_to_move(self, action):
        """The legal move an action index stands for in the current position."""
        move = self.encoding.action_to_move(self.board, action)
        if move not in self.board.legal_moves:
            raise chess.IllegalMoveError(f"action {action} ({move.uci()}) is not legal in {self.board.fen()}")
        return move

    @staticmethod
    def move_to_action(move):
        """Index of a move in the flat (64, 73) action space ("az4672" encoding), as a Python int."""
        from_square = move.from_square
        to_square = move.to_square
        promotion = move.promotion

        if promotion is None or promotion == chess.QUEEN:
            return from_square * 73 + to_square

        # Underpromotions use the last 9 slots of the from-square's row
        d = chess.square_file(to_square) - chess.square_file(from_square) + 1 # in {0, 1, 2}
        p = promotion - 2 # in {0, 1, 2}
        return from_square * 73 + 64 + p * 3 + d

    @staticmethod
    def get_piece_configuration(board):
        piece_map = np.zeros(64, dtype=np.int8)

        # Read the board's bitboards directly, which avoids building a Piece object per square
        white = board.occupied_co[chess.WHITE]
        piece_bitboards = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)
        for piece_type, bitboard in enumerate(piece_bitboards, 1):
            for square in chess.scan_forward(bitboard & white):
                piece_map[square] = piece_type
            for square in chess.scan_forward(bitboard & ~white):
                piece_map[square] = -piece_type

        return piece_map.reshape((8, 8))