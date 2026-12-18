| Feature   | Meaning | Data Type | Description |
|:---------------|:-------|:-------|:---------|
| rating           | Lichess puzzle rating | integer+ | Glicko2 Lichess puzzle rating (Oct 6th 2026) |
| epd              | Extended Position Description | string | chess position encoding (extension of Forsyth-Edwards Notation) |
| solution         | Puzzle solution | string | Sequence of moves that solve the puzzle (according to Lichess) |
| rating_dev       | Rating deviation | real | |
| to_move          | Side to move | categorical | White to move = 1, Black to move = 0 |
| cp_eval          | Centipawn evaluation | real | Stockfish 18 centipawn evaluation of the initial position |
| nodes            | Search tree nodes | integer+ | Number of nodes in Stockfish 18 search tree for the initial position |
| sel_depth        | Stockfish selective depth | integer+ | Depth of Stochfish's principle variation |
| white_material   | Total white material | integer+ | Sum of white's piece values on the current board |
| black_material   | Total black material | integer+ | Sum of black's piece values on the current board |
| material_balance | Material balance | integer+ | White_material - black_material |
| total_material   | Total material | integer+ | Sum of all piece values on the current board | 
| white_P          | White pawns | integer+ | Number of white pawns on the current board |
| white_N          | White knights | integer+ | Number of white knights on the current board |
| white_B          | White bishops | integer+ | Number of white bishops on the current board |
| white_R          | White rooks | integer+ | Number of white rooks on the current board |
| white_Q          | White queens | integer+ | Number of white queens on the current board |
| black_p          | Black pawns | integer+ | Number of black pawns on the current board |
| black_n          | Black knights | integer+ | Number of black knights on the current board |
| black_b          | Black bishops | integer+ | Number of black bishops on the current board |
| black_r          | Black rooks | integer+ | Number of black rooks on the current board |
| black_q          | Black queens | integer+ | Number of black queens on the current board |
| current_forks_L1 | Number of current forks | integer+ | Number of actual forks in the current position |
| threat_forks_L1  | Number of possible forks | integer+ | Number of possible forks after the current move |
| all_pins_L1      | Number of current pins | integer+ | Number of pins in the current position |
| meaningful_L1    | Number of meaningful moves | integer+ |Number of meaningful moves in the current position |
| winning_no_mate  | Long-term winning position | logical | True if current position is clearly winning with no forced mate |
| narrow_L1        | Narrow solution indicator | logical | True if only one meaningful move found in the current position |
| distance_L1      | Distances | integer+ | Sum of Chebyshev distances for all meaningful moves |
| all_narrow_sol   | All Narrow Solutions | integer+ | Number of narrow solutions on all levels |
| tree_size        | Number of meaningful moves | integer+ | Sum of meaningful moves on all levels | 
| sum_distance     | Sum of distances | integer+ | Sum of distances on all levels |
| pieces_L1        | Number of pieces | integer+ | Number of pieces in the current position |
| all_pieces_inv   | All pieces involved | integer+ | Number of distinct piece types on the board |
| branching_L2     | Branching on Level 2 | integer+ | Branching factor on Level 2 |
| avg_branching    | Average_branching | integer+ | Average branching factor |
| possible_L1      | Possible moves on Level 1 | integer+ | Number of all possible moves on level 1 |
| all_poss_moves   | All possible moves | integer+ | Number of all possible moves on all levels |
| move_ratio_L1    | Move ratio | real | Move ratio on level 1 |
| avg_distance     | Average distance | real | sum_distance/tree_size |
| discoveredCheck  | Discovered Check | logical | Is discovered check present in the solution? |
| deflection       | Deflection | logical | Is deflection present in the solution? |
| bishopEndgame    | Bishop Endgame | logical | Is the positon a bishop endgame? |
| quietMove        | Quiet Move | logical | Is quiet move present in the solution? |
| oneMove          | Mate in one indicator | logical | Is the solution a mate in one? |
| interference     | Interference | logical | Is interference present in the solution? |
| trappedPiece     | Trapped piece | logical | Is a trapped piece present in the solution? |
| endgame          | Endgame indicator | logical | Is the position an endgame? |
| fork             | Fork | logical | Is a fork present in the solution? |
| Bare             | Bare solving success | logical | Can Bare engine solve this puzzle? |
| Classical        | Classical solving success | logical | Can Classical engine solve this puzzle? |
| Maia-3 1320      | Weak Maia-3 solving success | logical | Can Maia-3 1320 rated engine solve this puzzle? |
| Maia-3 2700      | Strong Maia-3 solving success | logical | Can Maia-3 2700 rated engine solve this puzzle? |
| Otter            | Otter solving success | logical | Can Otter engine solve this puzzle? |
| PyTuroChamp      | PyTuroChamp solving success | logical | Can PyTuroChamp engine solve this puzzle? |
| Stockfish 1320   | Weak Stockfish solving success | logical | Can Stockfish 1320 rated engine solve this puzzle? |
| Stockfish 2700   | Strong Stockfish solving success | logical | Can Stockfish 2700 rated engine solve this puzzle? |
| Sunfish          | Sunfish solving success | logical | Can Sunfish engine solve this puzzle? |
