# -*- coding: utf-8 -*-
"""
Implementation of Othello AI using Minimax and Alpha-Beta Pruning algorithms.
The board is represented as a one-dimensional list of size 64.

"""

import numpy as np
import time
import random

SIZE = 8
MINIMAX_NODES = 0
ALPHABETA_NODES = 0
DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1),
              (0, -1),           (0, 1),
              (1, -1),  (1, 0),  (1, 1)]

def empty_board():
    board = ['.'] * (SIZE * SIZE)
    board[27], board[36] = 'W', 'W'
    board[28], board[35] = 'B', 'B'
    return board

def isonboard(x, y):
    return 0 <= x < SIZE and 0 <= y < SIZE

def get_flips(board, player, x, y):
    flips = []
    opponent = 'W' if player == 'B' else 'B'
    for dx, dy in DIRECTIONS:
        potential = []
        nx, ny = x + dx, y + dy
        while isonboard(nx, ny):
            idx = ny * SIZE + nx
            piece = board[idx]
            if piece == opponent:
                potential.append(idx)
                nx += dx
                ny += dy
            elif piece == player:
                flips.extend(potential)
                break
            else:
                break
    return flips

def actions(board, player):
    moves = []
    for i in range(len(board)):
        if board[i] == '.':
            r, c = divmod(i, SIZE)
            if get_flips(board, player, c, r):
                moves.append(i)
    return moves

def result(state, player, action):
    new_state = list(state)
    new_state[action] = player
    r, c = divmod(action, SIZE)
    for idx in get_flips(state, player, c, r):
        new_state[idx] = player
    return new_state

def check_board(state):
    if '.' not in state:
        b, w = state.count('B'), state.count('W')
        return 'B' if b > w else 'W' if w > b else 'D'
    if state.count('B') == 0: return 'W'
    if state.count('W') == 0: return 'B'
    return 'N'

def terminal(state):
    return check_board(state) != 'N'

def other(player):
    return 'W' if player == 'B' else 'B'

def boardd(board):
    print("\n   A B C D E F G H")
    for r in range(SIZE):
        row_str = f"{r + 1}| "
        for c in range(SIZE):
            row_str += board[r * SIZE + c] + " "
        print(row_str)
    print(f"Score B: {board.count('B')} | W: {board.count('W')}")
    print("-" * 30)

def utility(state, player):
    res = check_board(state)
    if res == player: return 100
    if res == other(player): return -100
    return 0

CORNERS = [0, 7, 56, 63]

def heuristic(state, player):
    opponent = other(player)
    disc_diff = state.count(player) - state.count(opponent)
    mobility = len(actions(state, player)) - len(actions(state, opponent))
    corner_score = 0
    for i in CORNERS:
        if state[i] == player:
            corner_score += 25
        elif state[i] == opponent:
            corner_score -= 25

    return disc_diff + 2 * mobility + corner_score

def random_player(board, player=None):
    moves = actions(board, player if player else 'B')
    if not moves: return None
    return random.choice(moves)

def minimax_player(board, player, depth=3):
    global MINIMAX_NODES
    def max_value(state, d):
        global MINIMAX_NODES
        MINIMAX_NODES += 1
        if d == 0 or terminal(state):
            val = utility(state, player) if terminal(state) else heuristic(state, player)
            return val, None

        moves = actions(state, player)
        if not moves:
            val, i = min_value(state, d-1)
            return val, None

        v, best = -np.inf, None
        for a in moves:
            val, i = min_value(result(state, player, a), d-1)
            if val > v: v, best = val, a
        return v, best

    def min_value(state, d):
        global MINIMAX_NODES
        MINIMAX_NODES += 1
        op = other(player)
        if d == 0 or terminal(state):
            val = utility(state, player) if terminal(state) else heuristic(state, player)
            return val, None

        moves = actions(state, op)
        if not moves:
            val, i = max_value(state, d-1)
            return val, None

        v, best = np.inf, None
        for a in moves:
            val, i = max_value(result(state, op, a), d-1)
            if val < v: v, best = val, a
        return v, best

    i, move = max_value(board, depth)
    return move

def alphabeta_player(board, player, depth=3):
    global ALPHABETA_NODES
    ALPHABETA_NODES += 1
    def max_value(state, alpha, beta, d):
        if d == 0 or terminal(state):
            val = utility(state, player) if terminal(state) else heuristic(state, player)
            return val, None

        moves = actions(state, player)
        if not moves:
            val, i = min_value(state, alpha, beta, d-1)
            return val, None

        v, best = -np.inf, None
        for a in moves:
            val, i = min_value(result(state, player, a), alpha, beta, d-1)
            if val > v: v, best = val, a
            alpha = max(alpha, v)
            if alpha >= beta: break
        return v, best

    def min_value(state, alpha, beta, d):
        op = other(player)
        if d == 0 or terminal(state):
            val = utility(state, player) if terminal(state) else heuristic(state, player)
            return val, None

        moves = actions(state, op)
        if not moves:
            val, i = max_value(state, alpha, beta, d-1)
            return val, None

        v, best = np.inf, None
        for a in moves:
            val, i = max_value(result(state, op, a), alpha, beta, d-1)
            if val < v: v, best = val, a
            beta = min(beta, v)
            if alpha >= beta: break
        return v, best

    i, move = max_value(board, -np.inf, np.inf, depth)
    return move

def play_game(black_agent, white_agent, N=1, depth=3):
    for i in range(N):
        global MINIMAX_NODES, ALPHABETA_NODES
        MINIMAX_NODES = 0
        ALPHABETA_NODES = 0
        board = empty_board()
        print(f"\nGAME START")
        boardd(board)
        pass_count = 0

        while True:
            # Black
            possible = actions(board, 'B')
            if possible:
                pass_count = 0
                t0 = time.time()

                if black_agent == random_player:
                    move = black_agent(board, 'B')
                else:
                    move = black_agent(board, 'B', depth)

                dt = time.time() - t0
                r, c = divmod(move, SIZE)
                print(f"B moves to {chr(ord('A')+c)}{r+1} (Index {move}) [Time: {dt:.4f}s]")
                board = result(board, 'B', move)
                boardd(board)
            else:
                print("B passes.")
                pass_count += 1
                if pass_count >= 2: break

            if terminal(board): break

            # White
            possible = actions(board, 'W')
            if possible:
                pass_count = 0
                t0 = time.time()

                if white_agent == random_player:
                    move = white_agent(board, 'W')
                else:
                    move = white_agent(board, 'W', depth)

                dt = time.time() - t0
                r, c = divmod(move, SIZE)
                print(f"W moves to {chr(ord('A')+c)}{r+1} (Index {move}) [Time: {dt:.4f}s]")
                board = result(board, 'W', move)
                boardd(board)
            else:
                print("W passes.")
                pass_count += 1
                if pass_count >= 2:
                  break

            if terminal(board):
              break

        print(f"WINNER: {check_board(board)}")
        print(f"Final Score: {{'B': {board.count('B')}, 'W': {board.count('W')}}}")
        print(f"Minimax Nodes: {MINIMAX_NODES}")
        print(f"Alpha-Beta Nodes: {ALPHABETA_NODES}")

if __name__ == "__main__":
    # Minimax vs Random
    # print("Minimax (B) vs Random (W) ")
    # play_game(minimax_player, random_player, depth=3)

    # Alpha-Beta vs Random
    # print("Alpha-Beta (B) vs Random (W)")
    # play_game(alphabeta_player, random_player, depth=3)

    # Minimax vs Alpha-Beta
    print("Minimax (B) vs Alpha-Beta (W)")
    play_game(minimax_player, alphabeta_player, depth=3)