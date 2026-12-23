/*
 * shortmsg_client.h — Clean C wrapper around the real shortMessage client library.
 *
 * Reads defaults from environment variables when fields are NULL / 0:
 *   SHORTMSG_RELAY   (default: SM_DEFAULT_RELAY)
 *   SHORTMSG_ID_DIR  (default: "./shortmsg_identity")
 *   SHORTMSG_NAME    (default: "ChessDuelPlayer")
 *   SHORTMSG_WAIT    (default: 25.0 seconds)
 */
#ifndef SHORTMSG_CLIENT_H
#define SHORTMSG_CLIENT_H

#include "shortmessage.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *relay_url;     /* NULL -> getenv("SHORTMSG_RELAY") or SM_DEFAULT_RELAY */
    const char *identity_dir;  /* NULL -> getenv("SHORTMSG_ID_DIR") or "./shortmsg_identity" */
    const char *display_name;  /* NULL -> getenv("SHORTMSG_NAME") or "ChessDuelPlayer" */
    double poll_wait_sec;      /* <= 0 -> getenv("SHORTMSG_WAIT") or 25.0 */
} ShortMsgConfig;

typedef struct {
    sm_client *client;
    double poll_wait_sec;
    char relay_url[256];
} ShortMsgClient;

/* Open an existing identity in identity_dir or register a new RSA-4096 identity. */
int shortmsg_open(ShortMsgClient *out, const ShortMsgConfig *cfg, int *created);

/* Close client and release resources. */
void shortmsg_close(ShortMsgClient *c);

/* Identity accessors. */
const char *shortmsg_md5(const ShortMsgClient *c);
const char *shortmsg_name(const ShortMsgClient *c);
const char *shortmsg_last_error(const ShortMsgClient *c);

/* Export this client's Contact QR JSON string (share with your opponent).
 * Returns 0 on success. Caller must free *out_qr with sm_string_free(). */
int shortmsg_export_qr(const ShortMsgClient *c, char **out_qr);

/* Add an opponent from their Contact QR JSON string.
 * If out_md5 is non-NULL (size >= 33), writes their 32-char md5 address. */
int shortmsg_add_contact_qr(ShortMsgClient *c, const char *qr_json, char out_md5[33]);

/* Send a 1:1 encrypted UTF-8 text message to a known contact md5. */
int shortmsg_send(ShortMsgClient *c, const char *to_md5, const char *text);

/* Poll inbox once (wait_sec < 0 uses c->poll_wait_sec; 0 checks immediately).
 * Caller must free *out_msgs with sm_messages_free(*out_msgs, *out_count). */
int shortmsg_poll(ShortMsgClient *c, double wait_sec, sm_message **out_msgs, size_t *out_count);

#ifdef __cplusplus
}
#endif

#endif /* SHORTMSG_CLIENT_H */
