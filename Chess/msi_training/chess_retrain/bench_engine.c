
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "chess_rules.h"
#include "ChessDuelBridge.h"

int sm_contacts(sm_client *c, sm_contact **out, size_t *count) {
    (void)c; (void)out; (void)count; return -1;
}
void sm_contacts_free(sm_contact *list, size_t count) {
    (void)list; (void)count;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <weights.json> [budget_sec]\n", argv[0]);
        return 1;
    }
    if (argc >= 3) {
        setenv("CD_SEARCH_BUDGET_SEC", argv[2], 1);
    }
    char err[256] = {0};
    CDWeightsModel *model = NULL;
    if (cd_weights_load(argv[1], &model, err, sizeof(err)) != 0) {
        fprintf(stderr, "ERR load %s: %s\n", argv[1], err);
        return 1;
    }
    setvbuf(stdout, NULL, _IOLBF, 0);
    char line[512];
    while (fgets(line, sizeof(line), stdin)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (strcmp(line, "QUIT") == 0) break;
        if (strncmp(line, "GO ", 3) == 0) {
            ChessBoard b;
            if (chess_board_from_fen(&b, line + 3) != 0) {
                printf("BESTMOVE none\n");
                continue;
            }
            char uci[6] = {0};
            if (cd_weights_choose_move(model, &b, uci) != 0) {
                printf("BESTMOVE none\n");
            } else {
                printf("BESTMOVE %s\n", uci);
            }
        }
    }
    cd_weights_free(model);
    return 0;
}
