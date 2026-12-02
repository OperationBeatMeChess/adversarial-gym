"""
Encodings between chess positions and the arrays and indices a model works with.

An encoding defines three things that have to agree with each other: how a board becomes the
model's input, how a move becomes an index into the policy output, and how an index becomes a
move again. Two are provided:

  "az4672"  The original encoding. 64 x 73 = 4672 actions indexed by the real from and to
            squares. The side to move's pieces are positive, but the board is not turned
            around for black, so black's pawns advance down the array.

  "lc0"     Leela Chess Zero's 1858-move policy. Everything is seen from the side to move:
            for black the ranks are mirrored, so the mover's pawns always advance up the
            array and promote on the last rank.

Use `get_encoding(name)` and call the methods on the class it returns.
"""

import chess
import numpy as np

from .lc0_moves import IDX_TO_MOVE

_MIRROR = 56  # square ^ 56 mirrors the rank and keeps the file (a1 <-> a8)


def _piece_array(board, mirror_ranks):
    """(8, 8) int8 piece placement, the side to move's pieces positive. Row 0 is rank 1.

    With `mirror_ranks` the ranks are reversed when black is to move, so row 0 is always the
    mover's back rank.
    """
    array = np.zeros(64, dtype=np.int8)
    mine = board.occupied_co[board.turn]
    flip = _MIRROR if mirror_ranks and not board.turn else 0
    piece_bitboards = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)
    for piece_type, bitboard in enumerate(piece_bitboards, 1):
        for square in chess.scan_forward(bitboard & mine):
            array[square ^ flip] = piece_type
        for square in chess.scan_forward(bitboard & ~mine):
            array[square ^ flip] = -piece_type
    return array.reshape((8, 8))


class ActionEncoding:
    """Interface of an encoding. All methods take the board the move belongs to."""

    name = None
    num_actions = None

    @staticmethod
    def observation(board):
        """The model's view of the board: an (8, 8) int8 array, the side to move's pieces positive."""
        raise NotImplementedError

    @staticmethod
    def board_array(observation, turn):
        """Undo `observation`: the (8, 8) array with white positive and row 0 as rank 1."""
        raise NotImplementedError

    @staticmethod
    def move_to_action(board, move):
        """Index of a move that is legal on `board`."""
        raise NotImplementedError

    @staticmethod
    def action_to_move(board, action):
        """The move an index stands for on `board`. It is not checked for legality."""
        raise NotImplementedError

    @classmethod
    def legal_actions(cls, board):
        """Indices of all legal moves, in the order python-chess generates them."""
        return [cls.move_to_action(board, move) for move in board.legal_moves]


class AZ4672(ActionEncoding):
    """The original 64 x 73 encoding on real board squares.

    Index = from_square * 73 + plane. Planes 0-63 are the to-square, which also covers queen
    promotions. Planes 64-72 are underpromotions: 3 pieces (knight, bishop, rook) x 3 directions.
    """

    name = "az4672"
    num_actions = 64 * 73

    @staticmethod
    def observation(board):
        return _piece_array(board, mirror_ranks=False)

    @staticmethod
    def board_array(observation, turn):
        return observation if turn else -observation

    @staticmethod
    def move_to_action(board, move):
        from_square = move.from_square
        to_square = move.to_square
        promotion = move.promotion

        if promotion is None or promotion == chess.QUEEN:
            return from_square * 73 + to_square

        d = chess.square_file(to_square) - chess.square_file(from_square) + 1  # in {0, 1, 2}
        p = promotion - 2  # in {0, 1, 2}
        return from_square * 73 + 64 + p * 3 + d

    @staticmethod
    def action_to_move(board, action):
        from_square, plane = divmod(int(action), 73)

        if plane < 64:
            to_square = plane
            # A pawn reaching the last rank through a to-square plane is a queen promotion
            is_promotion = board.piece_type_at(from_square) == chess.PAWN and chess.square_rank(to_square) in (0, 7)
            return chess.Move(from_square, to_square, chess.QUEEN if is_promotion else None)

        p, d = divmod(plane - 64, 3)
        to_file = chess.square_file(from_square) + d - 1
        to_rank = 0 if chess.square_rank(from_square) == 1 else 7
        return chess.Move(from_square, chess.square(to_file, to_rank), p + 2)


def _build_lc0_tables():
    """Lookup tables from (from_square * 64 + to_square) to the lc0 index, for mover-relative squares."""
    plain = [-1] * (64 * 64)
    promotions = {chess.QUEEN: {}, chess.ROOK: {}, chess.BISHOP: {}}
    for index, move in enumerate(IDX_TO_MOVE):
        key = move.from_square * 64 + move.to_square
        if move.promotion is None:
            plain[key] = index
        else:
            promotions[move.promotion][key] = index
    return plain, promotions


_LC0_PLAIN, _LC0_PROMOTIONS = _build_lc0_tables()


class Lc0(ActionEncoding):
    """Leela Chess Zero's 1858-move policy, with the board always seen from the side to move.

    The table has no separate entry for knight promotions: the plain move (e.g. "a7a8") stands
    for the knight promotion when a pawn makes it, and queen, rook and bishop promotions have
    their own entries. Turning an index back into a move therefore needs the board.
    """

    name = "lc0"
    num_actions = len(IDX_TO_MOVE)

    @staticmethod
    def observation(board):
        return _piece_array(board, mirror_ranks=True)

    @staticmethod
    def board_array(observation, turn):
        return observation if turn else -observation[::-1]

    @staticmethod
    def move_to_action(board, move):
        flip = 0 if board.turn else _MIRROR
        key = (move.from_square ^ flip) * 64 + (move.to_square ^ flip)
        promotion = move.promotion

        if promotion is None or promotion == chess.KNIGHT:
            action = _LC0_PLAIN[key]
            if action < 0:
                raise ValueError(f"{move.uci()} is not a move in the lc0 policy")
            return action
        return _LC0_PROMOTIONS[promotion][key]

    @staticmethod
    def action_to_move(board, action):
        move = IDX_TO_MOVE[action]
        flip = 0 if board.turn else _MIRROR
        from_square = move.from_square ^ flip
        to_square = move.to_square ^ flip
        promotion = move.promotion

        if promotion is None and board.piece_type_at(from_square) == chess.PAWN and chess.square_rank(to_square) in (0, 7):
            promotion = chess.KNIGHT
        return chess.Move(from_square, to_square, promotion)

    @staticmethod
    def legal_actions(board):
        # Same as the base class, inlined because this runs for every legal move of every training position
        flip = 0 if board.turn else _MIRROR
        actions = []
        for move in board.legal_moves:
            key = (move.from_square ^ flip) * 64 + (move.to_square ^ flip)
            promotion = move.promotion
            if promotion is None or promotion == chess.KNIGHT:
                actions.append(_LC0_PLAIN[key])
            else:
                actions.append(_LC0_PROMOTIONS[promotion][key])
        return actions


ENCODINGS = {encoding.name: encoding for encoding in (AZ4672, Lc0)}


def get_encoding(encoding):
    """Look up an encoding by name. An encoding class is returned as it is."""
    if isinstance(encoding, type) and issubclass(encoding, ActionEncoding):
        return encoding
    try:
        return ENCODINGS[encoding]
    except KeyError:
        raise ValueError(f"Unknown encoding '{encoding}'. Available: {list(ENCODINGS)}") from None
