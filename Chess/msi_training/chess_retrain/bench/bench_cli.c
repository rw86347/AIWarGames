#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include "chess_rules.h"
#include "ChessDuelBridge.h"

int sm_contacts(sm_client *c, sm_contact **out, size_t *count) { (void)c; (void)out; (void)count; return -1; }
void sm_contacts_free(sm_contact *list, size_t count) { (void)list; (void)count; }

/* Protocol (stdin/stdout, line based):
 *   go fen <FEN...> movetime <ms>   -> bestmove <uci> depth <d> nodes <n> score <cp> time <s> nps <n>
 *   eval fen <FEN...>              -> eval <cp stm>
 *   quit
 */
int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <chess_nnue.bin>\n", argv[0]); return 1; }
    char err[256] = {0};
    CDWeightsModel *model = NULL;
    if (cd_weights_load(argv[1], &model, err, sizeof(err)) != 0) { fprintf(stderr, "ERR load %s: %s\n", argv[1], err); return 1; }
    fprintf(stderr, "loaded %s nnue=%d\n", argv[1], cd_weights_is_nnue(model));
    setenv("CD_SEARCH_DEBUG", "1", 1);
    setvbuf(stdout, NULL, _IOLBF, 0);
    char line[1024];
    while (fgets(line, sizeof(line), stdin)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len-1]=='\n' || line[len-1]=='\r')) line[--len] = '\0';
        if (!strcmp(line, "quit") || !strcmp(line, "QUIT")) break;
        int is_go = !strncmp(line, "go fen ", 7);
        int is_eval = !strncmp(line, "eval fen ", 9);
        if (!is_go && !is_eval) { printf("ERR unknown command\n"); continue; }
        char *fen = line + (is_go ? 7 : 9);
        double mt_ms = 500.0;
        if (is_go) {
            char *mp = strstr(fen, " movetime ");
            if (mp) { mt_ms = atof(mp + 10); *mp = '\0'; }
        }
        ChessBoard b;
        if (chess_board_from_fen(&b, fen) != 0) { printf("ERR bad fen\n"); continue; }
        if (is_eval) { printf("eval %.2f\n", cd_weights_eval_stm(model, &b)); continue; }
        char buf[32];
        snprintf(buf, sizeof(buf), "%.4f", mt_ms / 1000.0);
        setenv("CD_SEARCH_BUDGET_SEC", buf, 1);
        /* capture the engine's stderr debug line */
        fflush(stderr);
        FILE *tmp = tmpfile();
        int saved = dup(2);
        if (tmp) dup2(fileno(tmp), 2);
        char uci[6] = {0};
        int rc = cd_weights_choose_move(model, &b, uci);
        fflush(stderr);
        dup2(saved, 2); close(saved);
        char dbg[512] = {0};
        if (tmp) { rewind(tmp); size_t n = fread(dbg, 1, sizeof(dbg)-1, tmp); dbg[n] = 0; fclose(tmp); }
        if (rc != 0) { printf("bestmove none\n"); continue; }
        int depth = 0; unsigned long nodes = 0; double score = 0, t = 0, nps = 0;
        char *p = strstr(dbg, "[search]");
        if (p) sscanf(p, "[search] move=%*s depth=%d score=%lfcp nodes=%lu time=%lfs nps=%lf", &depth, &score, &nodes, &t, &nps);
        printf("bestmove %s depth %d nodes %lu score %.1f time %.3f nps %.0f\n", uci, depth, nodes, score, t, nps);
    }
    cd_weights_free(model);
    return 0;
}
