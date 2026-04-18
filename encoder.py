import numpy as np
import chess


#converting fen to board tensors of size 18X8x8

class ChessBoardEncoder:

    def __init__(self):
        self.num_planes = 18

    def encode(self, fen):

        board = chess.Board(fen)

        planes = np.zeros((18, 8, 8), dtype=np.float32)

        # piece planes
        piece_map = board.piece_map()

        for square, piece in piece_map.items():

            row = 7 - chess.square_rank(square)
            col = chess.square_file(square)

            plane = self.get_piece_plane(piece)

            planes[plane, row, col] = 1

        # side to move
        if board.turn == chess.WHITE:
            planes[12, :, :] = 1

        # castling rights
        if board.has_kingside_castling_rights(chess.WHITE):
            planes[13, :, :] = 1

        if board.has_queenside_castling_rights(chess.WHITE):
            planes[14, :, :] = 1

        if board.has_kingside_castling_rights(chess.BLACK):
            planes[15, :, :] = 1

        if board.has_queenside_castling_rights(chess.BLACK):
            planes[16, :, :] = 1

        # move number normalization
        planes[17, :, :] = board.fullmove_number / 100.0

        return planes

    def get_piece_plane(self, piece):

        piece_type = piece.piece_type
        color = piece.color

        offset = 0 if color == chess.WHITE else 6

        mapping = {
            chess.PAWN: 0,
            chess.KNIGHT: 1,
            chess.BISHOP: 2,
            chess.ROOK: 3,
            chess.QUEEN: 4,
            chess.KING: 5
        }

        return mapping[piece_type] + offset
    

# fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
# board = chess.Board(fen)
# print(board)
# print(type(board))

# encoder = ChessBoardEncoder()

# tensor = encoder.encode(fen)

# print("Tensor shape:", tensor.shape)

# print("White pawn plane:")
# print(tensor[1])
# print(type(tensor))

# print("Total pieces encoded:", tensor[:12].sum())