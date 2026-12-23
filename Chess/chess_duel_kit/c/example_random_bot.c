/*
 * example_random_bot.c — Minimal starter bot showing how to plug any C AI
 * into Chess Duel over shortMSG.
 *
 * Replace random_ai_move() with your own engine!
 *
 * Usage:
 *   ./example_random_bot --id-dir ./bot_id --name RandomBot --print-qr
 *   ./example_random_bot --id-dir ./bot_id --name RandomBot --relay http://127.0.0.1:8765 \
 *       --host --peer-qr '<opponent_qr_json>' --game-id match-001
 *   ./example_random_bot --id-dir ./bot_id --name RandomBot --relay http://127.0.0.1:8765 \
 *       --guest --peer-qr '<opponent_qr_json>'
 */
#include "chess_duel.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* 1. Plug your AI in here! Return 0 on move, non-zero to resign. */
static int random_ai_move(const ChessBoard *board, char out_uci[6], void *user_ctx) {
    (void)user_ctx;
    ChessBoard copy = *board;
    ChessMove legal[CHESS_MAX_MOVES];
    int n = chess_gen_legal(&copy, legal);
    if (n <= 0) return -1;
    int pick = rand() % n;
    chess_move_to_uci(&legal[pick], out_uci);
    return 0;
}

int main(int argc, char **argv) {
    ShortMsgConfig cfg = {0};
    ChessDuelOptions opts = {0};
    opts.host_color = "white";
    opts.verbose = 1;
    const char *peer_qr = NULL;
    int print_qr = 0;
    unsigned int seed = (unsigned int)time(NULL);

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--id-dir") && i + 1 < argc) cfg.identity_dir = argv[++i];
        else if (!strcmp(argv[i], "--name") && i + 1 < argc) cfg.display_name = argv[++i];
        else if (!strcmp(argv[i], "--relay") && i + 1 < argc) cfg.relay_url = argv[++i];
        else if (!strcmp(argv[i], "--wait") && i + 1 < argc) cfg.poll_wait_sec = atof(argv[++i]);
        else if (!strcmp(argv[i], "--host")) opts.is_host = 1;
        else if (!strcmp(argv[i], "--guest")) opts.is_host = 0;
        else if (!strcmp(argv[i], "--color") && i + 1 < argc) opts.host_color = argv[++i];
        else if (!strcmp(argv[i], "--peer-qr") && i + 1 < argc) peer_qr = argv[++i];
        else if (!strcmp(argv[i], "--peer-md5") && i + 1 < argc) opts.opponent_md5 = argv[++i];
        else if (!strcmp(argv[i], "--game-id") && i + 1 < argc) opts.game_id = argv[++i];
        else if (!strcmp(argv[i], "--max-plies") && i + 1 < argc) opts.max_plies = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = (unsigned int)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--print-qr")) print_qr = 1;
        else if (!strcmp(argv[i], "--quiet")) opts.verbose = 0;
    }

    srand(seed);

    ShortMsgClient client;
    int created = 0;
    if (shortmsg_open(&client, &cfg, &created) != SM_OK) {
        fprintf(stderr, "Failed to open shortMSG identity.\n");
        return 1;
    }

    if (print_qr) {
        char *qr = NULL;
        if (shortmsg_export_qr(&client, &qr) == SM_OK && qr) {
            printf("%s\n", qr);
            sm_string_free(qr);
        }
        shortmsg_close(&client);
        return 0;
    }

    char peer_md5_buf[33] = {0};
    if (peer_qr) {
        if (shortmsg_add_contact_qr(&client, peer_qr, peer_md5_buf) != SM_OK) {
            fprintf(stderr, "Invalid --peer-qr: %s\n", shortmsg_last_error(&client));
            shortmsg_close(&client);
            return 1;
        }
        if (!opts.opponent_md5) opts.opponent_md5 = peer_md5_buf;
    }

    ChessDuelResult result;
    int rc = chess_duel_run(&client, &opts, random_ai_move, NULL, &result);
    if (rc != 0) {
        fprintf(stderr, "Match error (%d): %s\n", rc, shortmsg_last_error(&client));
        shortmsg_close(&client);
        return 2;
    }

    printf("RESULT %s %s plies=%d fen=%s\n",
           result.result, result.reason, result.plies_played, result.final_fen);
    shortmsg_close(&client);
    return 0;
}
