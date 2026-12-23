/*
 * test_chess_duel.c — Verification suite for chess_rules and chess_duel protocol.
 */
#include "chess_duel.h"

#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

static void test_perft(void) {
    ChessBoard b;
    chess_board_init(&b);

    uint64_t expected_start[5] = { 20ULL, 400ULL, 8902ULL, 197281ULL, 4865609ULL };
    for (int d = 1; d <= 5; d++) {
        uint64_t n = chess_perft(&b, d);
        printf("  perft(startpos, %d) = %" PRIu64 " (expected %" PRIu64 ")\n", d, n, expected_start[d - 1]);
        assert(n == expected_start[d - 1]);
    }

    const char *kiwipete = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    assert(chess_board_from_fen(&b, kiwipete) == 0);
    uint64_t expected_kiwi[3] = { 48ULL, 2039ULL, 97862ULL };
    for (int d = 1; d <= 3; d++) {
        uint64_t n = chess_perft(&b, d);
        printf("  perft(kiwipete, %d) = %" PRIu64 " (expected %" PRIu64 ")\n", d, n, expected_kiwi[d - 1]);
        assert(n == expected_kiwi[d - 1]);
    }
}

static void test_fen_and_uci(void) {
    ChessBoard b;
    char fen[128];

    chess_board_init(&b);
    assert(chess_board_to_fen(&b, fen, sizeof(fen)) > 0);
    assert(strcmp(fen, CHESS_START_FEN) == 0);

    /* Fool's Mate -> checkmate 0-1 */
    assert(chess_apply_uci(&b, "f2f3") == 0);
    assert(chess_apply_uci(&b, "e7e5") == 0);
    assert(chess_apply_uci(&b, "g2g4") == 0);
    assert(chess_apply_uci(&b, "d8h4") == 0);
    assert(chess_status(&b) == CHESS_STATUS_CHECKMATE);
    assert(strcmp(chess_result_str(&b), "0-1") == 0);

    /* Illegal move rejection */
    chess_board_init(&b);
    assert(chess_apply_uci(&b, "e2e5") != 0);
    assert(chess_apply_uci(&b, "e7e5") != 0); /* wrong side */
    assert(chess_apply_uci(&b, "zzzz") != 0);

    /* Castling & en passant */
    assert(chess_board_from_fen(&b, "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1") == 0);
    assert(chess_apply_uci(&b, "e1g1") == 0);
    assert(b.sq[chess_sq(0, 6)] == CHESS_WK);
    assert(b.sq[chess_sq(0, 5)] == CHESS_WR);
    assert(chess_apply_uci(&b, "e8c8") == 0);
    assert(b.sq[chess_sq(7, 2)] == CHESS_BK);
    assert(b.sq[chess_sq(7, 3)] == CHESS_BR);

    /* En passant capture */
    assert(chess_board_from_fen(&b, "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3") == 0);
    assert(chess_apply_uci(&b, "e5d6") == 0);
    assert(b.sq[chess_sq(5, 3)] == CHESS_WP);
    assert(b.sq[chess_sq(4, 3)] == CHESS_EMPTY);

    /* Promotion */
    assert(chess_board_from_fen(&b, "4k3/P7/8/8/8/8/8/4K3 w - - 0 1") == 0);
    assert(chess_apply_uci(&b, "a7a8q") == 0);
    assert(b.sq[chess_sq(7, 0)] == CHESS_WQ);

    /* Stalemate */
    assert(chess_board_from_fen(&b, "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1") == 0);
    assert(chess_status(&b) == CHESS_STATUS_STALEMATE);
    assert(strcmp(chess_result_str(&b), "1/2-1/2") == 0);

    /* Insufficient material */
    assert(chess_board_from_fen(&b, "4k3/8/8/8/8/8/8/4K3 w - - 0 1") == 0);
    assert(chess_status(&b) == CHESS_STATUS_INSUFFICIENT_MATERIAL);

    assert(chess_board_from_fen(&b, "4k3/8/8/2b5/8/2B5/8/4K3 w - - 0 1") == 0);
    /* c3 (r=2,c=2 -> even) and c5 (r=4,c=2 -> even): same square color -> insufficient */
    assert(chess_status(&b) == CHESS_STATUS_INSUFFICIENT_MATERIAL);

    /* Threefold repetition */
    chess_board_init(&b);
    const char *rep_moves[8] = {"g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"};
    for (int i = 0; i < 8; i++) assert(chess_apply_uci(&b, rep_moves[i]) == 0);
    assert(chess_status(&b) == CHESS_STATUS_THREEFOLD);
    assert(strcmp(chess_result_str(&b), "1/2-1/2") == 0);

    /* 50-move rule */
    assert(chess_board_from_fen(&b, "4k3/8/8/8/8/8/4R3/4K3 w - - 100 60") == 0);
    assert(chess_status(&b) == CHESS_STATUS_FIFTY_MOVE);

    printf("  FEN, UCI, castling, EP, promotion, mate, stalemate, threefold, 50-move OK\n");
}

static void test_protocol(void) {
    char buf[512];
    ChessDuelMsg in, out;

    /* challenge */
    memset(&in, 0, sizeof(in));
    in.type = CD_MSG_CHALLENGE;
    strcpy(in.game_id, "match-42");
    strcpy(in.host_color, "white");
    strcpy(in.fen, CHESS_START_FEN);
    strcpy(in.time_control, "300+0");
    assert(chess_duel_encode(&in, buf, sizeof(buf)) > 0);
    assert(chess_duel_decode(buf, &out) == 0);
    assert(out.type == CD_MSG_CHALLENGE);
    assert(strcmp(out.game_id, "match-42") == 0);
    assert(strcmp(out.host_color, "white") == 0);
    assert(strcmp(out.fen, CHESS_START_FEN) == 0);

    /* move */
    memset(&in, 0, sizeof(in));
    in.type = CD_MSG_MOVE;
    strcpy(in.game_id, "match-42");
    in.ply = 1;
    strcpy(in.uci, "e2e4");
    strcpy(in.fen, "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1");
    assert(chess_duel_encode(&in, buf, sizeof(buf)) > 0);
    assert(chess_duel_decode(buf, &out) == 0);
    assert(out.type == CD_MSG_MOVE);
    assert(out.ply == 1);
    assert(strcmp(out.uci, "e2e4") == 0);
    assert(chess_duel_fen_core_equal(out.fen, in.fen));

    /* gameover */
    memset(&in, 0, sizeof(in));
    in.type = CD_MSG_GAMEOVER;
    strcpy(in.game_id, "match-42");
    strcpy(in.result, "1-0");
    strcpy(in.reason, "checkmate");
    assert(chess_duel_encode(&in, buf, sizeof(buf)) > 0);
    assert(chess_duel_decode(buf, &out) == 0);
    assert(out.type == CD_MSG_GAMEOVER);
    assert(strcmp(out.result, "1-0") == 0);
    assert(strcmp(out.reason, "checkmate") == 0);

    /* rematch */
    memset(&in, 0, sizeof(in));
    in.type = CD_MSG_REMATCH;
    strcpy(in.game_id, "match-42");
    strcpy(in.new_game_id, "match-43");
    in.swap_colors = 1;
    assert(chess_duel_encode(&in, buf, sizeof(buf)) > 0);
    assert(chess_duel_decode(buf, &out) == 0);
    assert(out.type == CD_MSG_REMATCH);
    assert(strcmp(out.new_game_id, "match-43") == 0);
    assert(out.swap_colors == 1);

    /* Non-chess messages must be ignored */
    assert(chess_duel_decode("hello friend!", &out) != 0);
    assert(chess_duel_decode("{\"proto\":\"other/1\",\"game_id\":\"1\",\"type\":\"move\"}", &out) != 0);

    printf("  chessduel/1 protocol encode/decode OK\n");
}

int main(void) {
    printf("Running C chess_duel_kit tests...\n");
    test_perft();
    test_fen_and_uci();
    test_protocol();
    printf("ALL C TESTS PASSED!\n");
    return 0;
}
