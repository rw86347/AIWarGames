UNAME_S := $(shell uname -s)
CC ?= cc
CFLAGS_COMMON = -std=c11 -O2 -Wall -Wextra -Wno-deprecated-declarations -I. -Ishortmessage -Ithird_party

ifeq ($(UNAME_S),Darwin)
  CFLAGS ?= $(CFLAGS_COMMON)
  LDFLAGS ?= -framework Security -framework CoreFoundation -lm
else
  CFLAGS ?= $(CFLAGS_COMMON) -D_GNU_SOURCE
  LDFLAGS ?= -lcrypto -lm
endif

LIB_OBJS = chess_rules.o shortmsg_client.o chess_duel.o shortmessage.o qrcodegen.o

.PHONY: all test clean

all: libchessduel.a example_random_bot example_weights_bot test_chess_duel

chess_rules.o: chess_rules.c chess_rules.h
	$(CC) $(CFLAGS) -c chess_rules.c -o $@

shortmsg_client.o: shortmsg_client.c shortmsg_client.h shortmessage/shortmessage.h
	$(CC) $(CFLAGS) -c shortmsg_client.c -o $@

chess_duel.o: chess_duel.c chess_duel.h chess_rules.h shortmsg_client.h
	$(CC) $(CFLAGS) -c chess_duel.c -o $@

shortmessage.o: shortmessage/shortmessage.c shortmessage/shortmessage.h
	$(CC) $(CFLAGS) -Wno-unused-function -Wno-unused-parameter -c shortmessage/shortmessage.c -o $@

qrcodegen.o: third_party/qrcodegen.c third_party/qrcodegen.h
	$(CC) $(CFLAGS) -Wno-unused-parameter -c third_party/qrcodegen.c -o $@

libchessduel.a: $(LIB_OBJS)
	ar rcs $@ $(LIB_OBJS)

example_random_bot: example_random_bot.c libchessduel.a
	$(CC) $(CFLAGS) example_random_bot.c libchessduel.a $(LDFLAGS) -o $@

example_weights_bot: example_weights_bot.c libchessduel.a
	$(CC) $(CFLAGS) example_weights_bot.c libchessduel.a $(LDFLAGS) -o $@

test_chess_duel: test_chess_duel.c libchessduel.a
	$(CC) $(CFLAGS) test_chess_duel.c libchessduel.a $(LDFLAGS) -o $@

test: test_chess_duel
	./test_chess_duel

clean:
	rm -f *.o libchessduel.a example_random_bot example_weights_bot test_chess_duel
