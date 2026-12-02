"""
Tests for the chess encodings ("az4672" and "lc0") and for ChessEnv using them.

Run with pytest, or directly: python tests/test_chess_encoding.py
"""
import random

import chess
import numpy as np
import pytest

from adversarial_gym.chess_encoding import AZ4672, ENCODINGS, Lc0, get_encoding
from adversarial_gym.chess_env import ChessEnv
from adversarial_gym.lc0_moves import IDX_TO_MOVE, MOVE_TO_IDX

BOTH = [AZ4672, Lc0]

PROMOTION_FENS = [
    "1n2k3/P1P5/8/8/8/8/8/4K3 w - - 0 1",      # white: push on a7 and c7, capture on b8
    "4k3/8/8/8/8/8/p1p5/1N2K3 b - - 0 1",      # the same position for black
    "r3k2r/1P4P1/8/8/8/8/8/4K3 w kq - 0 1",    # white: captures into both corners
    "4k3/8/8/8/8/8/1p4p1/R3K2R b KQ - 0 1",    # black: captures into both corners
]
CHESS960_FEN = "bnrqkrnb/pppppppp/8/8/8/8/PPPPPPPP/BNRQKRNB w KQkq - 0 1"


def random_positions(games=30, plies=120, seed=0):
    rng = random.Random(seed)
    for _ in range(games):
        board = chess.Board()
        for _ in range(plies):
            if board.is_game_over():
                break
            yield board
            board.push(rng.choice(list(board.legal_moves)))
    for fen in PROMOTION_FENS:
        yield chess.Board(fen)


# ---------------------------------------------------------------- lc0 table

def test_lc0_table():
    assert len(IDX_TO_MOVE) == 1858 == Lc0.num_actions
    assert all(MOVE_TO_IDX[move] == index for index, move in enumerate(IDX_TO_MOVE))
    plain, queen, rook, bishop = (chess.Move.from_uci(u) for u in ("e7e8", "e7e8q", "e7e8r", "e7e8b"))
    assert len({MOVE_TO_IDX[plain], MOVE_TO_IDX[queen], MOVE_TO_IDX[rook], MOVE_TO_IDX[bishop]}) == 4
    assert chess.Move.from_uci("e7e8n") not in MOVE_TO_IDX


def test_get_encoding():
    assert get_encoding("lc0") is Lc0 and get_encoding("az4672") is AZ4672 and get_encoding(Lc0) is Lc0
    assert set(ENCODINGS) == {"az4672", "lc0"}
    with pytest.raises(ValueError):
        get_encoding("nope")


# ---------------------------------------------------------------- moves <-> indices

@pytest.mark.parametrize("encoding", BOTH)
def test_every_legal_move_round_trips(encoding):
    checked = 0
    for board in random_positions():
        actions = [encoding.move_to_action(board, move) for move in board.legal_moves]
        assert actions == encoding.legal_actions(board)
        assert len(set(actions)) == len(actions), f"two moves share an index in {board.fen()}"
        assert all(0 <= a < encoding.num_actions for a in actions)
        for move, action in zip(board.legal_moves, actions):
            assert encoding.action_to_move(board, action) == move, (board.fen(), move.uci(), action)
            checked += 1
    assert checked > 50_000


def test_every_lc0_index_round_trips_for_both_colours():
    """Each of the 1858 indices decodes to a move that encodes back to it, with a pawn or a piece moving."""
    for turn in (chess.WHITE, chess.BLACK):
        for index, table_move in enumerate(IDX_TO_MOVE):
            from_square = table_move.from_square if turn else chess.square_mirror(table_move.from_square)
            pawn_can_promote = (chess.square_rank(table_move.from_square) == 6 and chess.square_rank(table_move.to_square) == 7
                                and abs(chess.square_file(table_move.from_square) - chess.square_file(table_move.to_square)) <= 1)
            pieces = [chess.PAWN] if table_move.promotion else [chess.QUEEN] + ([chess.PAWN] if pawn_can_promote else [])
            for piece_type in pieces:
                board = chess.Board(None)
                board.turn = turn
                board.set_piece_at(from_square, chess.Piece(piece_type, turn))
                move = Lc0.action_to_move(board, index)
                assert Lc0.move_to_action(board, move) == index
                if piece_type == chess.PAWN:
                    assert move.promotion == (table_move.promotion or chess.KNIGHT)
                else:
                    assert move.promotion is None


@pytest.mark.parametrize("encoding", BOTH)
@pytest.mark.parametrize("fen", PROMOTION_FENS)
def test_promotions_are_distinct(encoding, fen):
    board = chess.Board(fen)
    promotions = [move for move in board.legal_moves if move.promotion]
    assert {move.promotion for move in promotions} == {chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT}
    actions = [encoding.move_to_action(board, move) for move in promotions]
    assert len(set(actions)) == len(actions)
    assert [encoding.action_to_move(board, action) for action in actions] == promotions


@pytest.mark.parametrize("encoding", BOTH)
def test_chess960_castling(encoding):
    board = chess.Board(CHESS960_FEN, chess960=True)
    for uci in ("g1f3", "g8f6", "g2g3", "g7g6", "h1g2", "h8g7"):
        board.push_uci(uci)
    for _ in range(2):  # white, then black
        castling = [move for move in board.legal_moves if board.is_castling(move)]
        assert castling, board.fen()
        for move in board.legal_moves:
            assert encoding.action_to_move(board, encoding.move_to_action(board, move)) == move
        board.push(castling[0])


# ---------------------------------------------------------------- observations

def test_lc0_sees_every_position_from_the_side_to_move():
    """A position and its colour-swapped mirror image must look identical, moves included."""
    for board in random_positions(games=15):
        mirrored = board.mirror()
        assert np.array_equal(Lc0.observation(board), Lc0.observation(mirrored))
        assert sorted(Lc0.legal_actions(board)) == sorted(Lc0.legal_actions(mirrored))


def test_lc0_observation_orientation():
    board = chess.Board()
    back_rank = [4, 2, 3, 5, 6, 3, 2, 4]
    for _ in range(2):  # white to move, then black to move
        observation = Lc0.observation(board)
        assert observation.dtype == np.int8 and observation.shape == (8, 8)
        assert observation[0].tolist() == back_rank, "row 0 is the mover's back rank"
        assert observation[7].tolist() == [-v for v in back_rank]
        board.push_uci("a2a3" if board.turn else "a7a6")
    board = chess.Board()
    board.push_uci("e2e4")  # black to move: white's e-pawn is now on the mover's 5th rank
    observation = Lc0.observation(board)
    assert observation[4, 4] == -1 and observation[6, 4] == 0 and observation[1].tolist() == [1] * 8


def test_az4672_matches_the_original_helpers():
    for board in random_positions(games=10):
        sign = 1 if board.turn else -1
        assert np.array_equal(AZ4672.observation(board), sign * ChessEnv.get_piece_configuration(board))
        assert AZ4672.legal_actions(board) == [ChessEnv.move_to_action(move) for move in board.legal_moves]


@pytest.mark.parametrize("encoding", BOTH)
def test_board_array_undoes_observation(encoding):
    for board in random_positions(games=5):
        array = encoding.board_array(encoding.observation(board), board.turn)
        assert np.array_equal(array, ChessEnv.get_piece_configuration(board))


# ---------------------------------------------------------------- ChessEnv

@pytest.mark.parametrize("name", ["az4672", "lc0"])
def test_env_plays_the_same_game_as_python_chess(name):
    encoding = get_encoding(name)
    env = ChessEnv(encoding=name)
    rng = random.Random(1)
    for _ in range(5):
        observation, _ = env.reset()
        board = chess.Board()
        for _ in range(150):
            assert np.array_equal(observation[0], encoding.observation(board))
            assert bool(observation[1][0]) == board.turn
            actions = env.action_space.legal_actions
            assert env.action_space.action_space_size == encoding.num_actions
            assert [env.action_to_move(a) for a in actions] == list(board.legal_moves)
            action = rng.choice(actions)
            board.push(encoding.action_to_move(board, action))
            observation, _, terminated, _, _ = env.step(action)
            assert env.board.fen() == board.fen()
            if terminated:
                assert board.is_game_over(claim_draw=True)
                break


@pytest.mark.parametrize("name", ["az4672", "lc0"])
def test_env_rejects_illegal_actions(name):
    env = ChessEnv(encoding=name)
    env.reset()
    legal = set(env.action_space.legal_actions)
    illegal = next(a for a in range(env.action_space.action_space_size) if a not in legal)
    with pytest.raises(ValueError):
        env.step(illegal)


@pytest.mark.parametrize("name", ["az4672", "lc0"])
def test_env_does_not_reuse_a_promotion_for_another_piece(name):
    """One index can mean a pawn promotion in one position and a plain piece move in another."""
    encoding = get_encoding(name)
    env = ChessEnv(encoding=name)
    shared_promotion = chess.KNIGHT if name == "lc0" else chess.QUEEN  # the promotion that uses the plain index

    env.set_string_representation("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    action = encoding.move_to_action(env.board, chess.Move(chess.A7, chess.A8, shared_promotion))
    env.step(action)
    assert env.board.piece_type_at(chess.A8) == shared_promotion

    env.set_string_representation("4k3/R7/8/8/8/8/8/4K3 w - - 0 1")
    assert encoding.move_to_action(env.board, chess.Move(chess.A7, chess.A8)) == action
    env.step(action)
    assert env.board.piece_type_at(chess.A8) == chess.ROOK, "the rook must stay a rook"


@pytest.mark.parametrize("name", ["az4672", "lc0"])
def test_env_set_board_state_undoes_the_observation(name):
    env = ChessEnv(encoding=name)
    for board in random_positions(games=3):
        env.set_string_representation(board.fen())
        observation = env._get_canonical_observation()
        expected = env.board.piece_map()
        env.board.clear_board()
        env.set_board_state(observation)
        assert env.board.piece_map() == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
