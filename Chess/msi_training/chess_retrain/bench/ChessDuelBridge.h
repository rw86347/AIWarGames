#ifndef CHESS_DUEL_BRIDGE_H
#define CHESS_DUEL_BRIDGE_H

#include "chess_rules.h"
#include "shortmsg_client.h"
#include "chess_duel.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CDWeightsModel CDWeightsModel;

/* Load AI weights: legacy chess_weights*.json (773 -> h MLP, white + black nets) or a
 * HalfKP NNUE chess_nnue.bin ("CDNNUE01" magic, detected by content, not extension).
 * Returns 0 on success, -1 on error (with message in err_buf). */
int cd_weights_load(const char *path, CDWeightsModel **out_model, char *err_buf, size_t err_size);
void cd_weights_free(CDWeightsModel *model);
int cd_weights_games_trained(const CDWeightsModel *model);
/* 1 if the loaded model is a HalfKP NNUE (.bin), 0 for legacy JSON MLP. */
int cd_weights_is_nnue(const CDWeightsModel *model);
/* Static evaluation of board from the side-to-move perspective, in centipawns (testing/debug). */
float cd_weights_eval_stm(const CDWeightsModel *model, const ChessBoard *board);

/* Choose the best legal UCI move for board->side using exact chess_wargames.c math
 * (including terminal checkmate/draw scoring). Returns 0 on success, -1 if no legal moves. */
int cd_weights_choose_move(const CDWeightsModel *model, const ChessBoard *board, char out_uci[6]);

/* Convenience wrapper for Swift: returns number of legal moves and fills uci_buf
 * as newline-separated UCI strings (or count only if uci_buf == NULL). */
int cd_board_legal_ucis(const ChessBoard *board, char *uci_buf, size_t buf_size);

/* Convenience wrapper for Swift: returns 0 if move applied, -1 if illegal. */
int cd_board_apply_uci(ChessBoard *board, const char *uci);

/* Convenience wrapper for Swift: apply 2.0s turn timeout (lose-your-turn pass).
 * Returns CHESS_PASS_OK (0), CHESS_PASS_IN_CHECK_LOSS (1), or CHESS_PASS_INVALID (-1). */
int cd_board_apply_turn_timeout(ChessBoard *board);

/* Convenience wrapper for Swift: exports FEN to buf. */
int cd_board_fen(const ChessBoard *board, char *buf, size_t buf_size);

/* Convenience wrapper for Swift: returns ChessStatus (int). */
int cd_board_status(const ChessBoard *board);

/* Convenience wrapper for Swift: checks if color (0=W, 1=B) is in check. */
int cd_board_in_check(const ChessBoard *board, int color);

/* Convenience wrapper for Swift: returns square index (0..63) of king for color, or -1. */
int cd_board_king_sq(const ChessBoard *board, int color);

/* Convenience wrapper for Swift: contact list count & indexed access. */
typedef struct {
    char md5[33];
    char name[128];
} CDContactInfo;

int cd_shortmsg_list_contacts(ShortMsgClient *c, CDContactInfo *out_list, int max_count);

#ifdef __cplusplus
}
#endif

#endif /* CHESS_DUEL_BRIDGE_H */

