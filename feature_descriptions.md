| Feature   | Meaning | Data Type | Description |
|:---------------|:-------|:-------|:---------|
| rating     | Lichess puzzle rating | integer+ | Glicko2 Lichess puzzle rating (Oct 6th 2026) |
| epd        | Extended Position Description | string | chess position encoding (extension of Forsyth-Edwards Notation) |
| solution   | Puzzle solution | string | Sequence of moves that solve the puzzle (according to Lichess) |
| rating_dev | Rating deviation | real | |
| to_move    | Side to move | categorical | White to move = 1, Black to move = 0 |
| cp_eval    | Centipawn evaluation | real | Stockfish 18 centipawn evaluation of the initial position |
| nodes      | Search tree nodes | integer+ | Number of nodes in Stockfish 18 search tree for the initial position |