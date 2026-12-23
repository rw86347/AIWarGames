/*
 * shortmsg_client.c — Clean C wrapper around the real shortMessage client library.
 */
#include "shortmsg_client.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *pick_str(const char *explicit_val, const char *env_name, const char *fallback) {
    if (explicit_val && explicit_val[0]) return explicit_val;
    const char *e = getenv(env_name);
    if (e && e[0]) return e;
    return fallback;
}

int shortmsg_open(ShortMsgClient *out, const ShortMsgConfig *cfg, int *created) {
    if (!out) return SM_ERR_ARG;
    memset(out, 0, sizeof(*out));

    const char *id_dir = pick_str(cfg ? cfg->identity_dir : NULL, "SHORTMSG_ID_DIR", "./shortmsg_identity");
    const char *name   = pick_str(cfg ? cfg->display_name : NULL, "SHORTMSG_NAME", "ChessDuelPlayer");
    const char *relay  = pick_str(cfg ? cfg->relay_url : NULL, "SHORTMSG_RELAY", SM_DEFAULT_RELAY);

    double wait_s = (cfg && cfg->poll_wait_sec > 0.0) ? cfg->poll_wait_sec : 0.0;
    if (wait_s <= 0.0) {
        const char *ew = getenv("SHORTMSG_WAIT");
        if (ew && ew[0]) wait_s = atof(ew);
    }
    if (wait_s <= 0.0) wait_s = SM_DEFAULT_WAIT;
    if (wait_s > SM_RELAY_MAX_WAIT) wait_s = SM_RELAY_MAX_WAIT;

    sm_client *cli = NULL;
    int cr = 0;
    int rc = sm_open(id_dir, name, &cli, &cr);
    if (rc != SM_OK) return rc;

    rc = sm_set_relay(cli, relay);
    if (rc != SM_OK) {
        sm_close(cli);
        return rc;
    }

    out->client = cli;
    out->poll_wait_sec = wait_s;
    snprintf(out->relay_url, sizeof(out->relay_url), "%s", relay);
    if (created) *created = cr;
    return SM_OK;
}

void shortmsg_close(ShortMsgClient *c) {
    if (!c) return;
    if (c->client) {
        sm_close(c->client);
        c->client = NULL;
    }
}

const char *shortmsg_md5(const ShortMsgClient *c) {
    return (c && c->client) ? sm_md5(c->client) : "";
}

const char *shortmsg_name(const ShortMsgClient *c) {
    return (c && c->client) ? sm_name(c->client) : "";
}

const char *shortmsg_last_error(const ShortMsgClient *c) {
    return (c && c->client) ? sm_last_error(c->client) : "uninitialized client";
}

int shortmsg_export_qr(const ShortMsgClient *c, char **out_qr) {
    if (!c || !c->client || !out_qr) return SM_ERR_ARG;
    return sm_qr_payload(c->client, out_qr);
}

int shortmsg_add_contact_qr(ShortMsgClient *c, const char *qr_json, char out_md5[33]) {
    if (!c || !c->client || !qr_json) return SM_ERR_ARG;
    int rc = sm_add_contact_qr(c->client, qr_json);
    if (rc != SM_OK) return rc;

    if (out_md5) {
        out_md5[0] = '\0';
        const char *p = strstr(qr_json, "\"md5\"");
        if (p) {
            p = strchr(p + 5, '"');
            if (p) {
                p++;
                size_t i = 0;
                while (p[i] && p[i] != '"' && i < 32) {
                    out_md5[i] = p[i];
                    i++;
                }
                out_md5[i] = '\0';
            }
        }
    }
    return SM_OK;
}

int shortmsg_send(ShortMsgClient *c, const char *to_md5, const char *text) {
    if (!c || !c->client || !to_md5 || !text) return SM_ERR_ARG;
    return sm_send_text(c->client, to_md5, text, NULL);
}

int shortmsg_poll(ShortMsgClient *c, double wait_sec, sm_message **out_msgs, size_t *out_count) {
    if (!c || !c->client || !out_msgs || !out_count) return SM_ERR_ARG;
    double w = (wait_sec < 0.0) ? c->poll_wait_sec : wait_sec;
    return sm_poll(c->client, w, out_msgs, out_count);
}
