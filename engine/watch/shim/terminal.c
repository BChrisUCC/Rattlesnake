/* The terminal for the line editor of a chat: single keys while a line is written, the usual way at all other times, also after a signal or a crash. */
#define _GNU_SOURCE
#include "terminal.h"
#include <errno.h>
#include <poll.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

static struct termios usual;
static atomic_int is_raw, is_answering, stops, is_ready;

static void say(const char *text) {
    ssize_t done = write(2, text, strlen(text));
    (void)done;
}

void terminal_restore(void) {
    if (!atomic_exchange(&is_raw, 0)) return;
    int error = errno;
    say("\x1b[?2004l");
    tcsetattr(0, TCSANOW, &usual);
    errno = error;
}

static void on_signal(int signal) {
    /* Ctrl+C ends an answer. If that doesn't help, the third one ends the program. */
    if (signal == SIGINT && atomic_load(&is_answering) && atomic_fetch_add(&stops, 1) < 2) return;
    terminal_restore();
    struct sigaction action = {0};
    action.sa_handler = SIG_DFL;
    sigaction(signal, &action, 0);
    raise(signal);
}

/* Once, before the first line. A signal that is ignored or that has a handler already keeps what it has. 1 if Linux refuses. */
uint32_t terminal_ready(void) {
    if (atomic_exchange(&is_ready, 1)) return 0;
    static const int all[] = {SIGINT, SIGTERM, SIGHUP, SIGQUIT, SIGILL, SIGTRAP, SIGSEGV, SIGBUS, SIGFPE, SIGABRT};
    struct sigaction action = {0}, old;
    action.sa_handler = on_signal;
    action.sa_flags = SA_RESTART | SA_ONSTACK;
    sigemptyset(&action.sa_mask);
    uint32_t failed = atexit(terminal_restore) != 0;
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) {
        if (sigaction(all[i], 0, &old)) failed = 1;
        else if (!(old.sa_flags & SA_SIGINFO) && old.sa_handler == SIG_DFL) failed |= sigaction(all[i], &action, 0) != 0;
    }
    return failed;
}

/* Keys come one by one and aren't shown, Ctrl+C is a key, and a pasted text has marks around it. 1 if Linux refuses. */
uint32_t terminal_raw(void) {
    if (atomic_load(&is_raw)) return 0;
    if (tcgetattr(0, &usual)) return 1;
    struct termios own = usual;
    own.c_lflag &= ~(tcflag_t)(ICANON | ECHO | ISIG | IEXTEN);
    own.c_iflag &= ~(tcflag_t)(IXON | ICRNL | INLCR | IGNCR | ISTRIP);
    own.c_cc[VMIN] = 1;
    own.c_cc[VTIME] = 0;
    atomic_store(&is_raw, 1);
    if (tcsetattr(0, TCSADRAIN, &own)) {
        atomic_store(&is_raw, 0);
        return 1;
    }
    say("\x1b[?2004h");
    return 0;
}

uint32_t terminal_usual(void) {
    terminal_restore();
    return 0;
}

/* Waits so many milliseconds for keys, or for ever if that is negative. Gives how many bytes came, 0 at the end of the input, or -1 if nothing came. */
int32_t terminal_keys(uint8_t *to, size_t room, int32_t wait) {
    struct pollfd own = {.fd = 0, .events = POLLIN};
    for (;;) {
        int found = poll(&own, 1, wait);
        if (found == 0) return -1;
        if (found < 0 && errno == EINTR) continue;
        if (found < 0) return 0;
        ssize_t count = read(0, to, room);
        if (count < 0 && (errno == EINTR || errno == EAGAIN)) continue;
        return count < 0 ? 0 : (int32_t)count;
    }
}

/* Columns, and lines times 65536. 0 if the terminal doesn't say. */
uint32_t terminal_size(void) {
    struct winsize size = {0};
    if (ioctl(2, TIOCGWINSZ, &size) || !size.ws_col || !size.ws_row) return 0;
    return (uint32_t)size.ws_row << 16 | size.ws_col;
}

/* From now on, Ctrl+C is only noted, or ends the program again. */
uint32_t terminal_answers(uint32_t is_on) {
    atomic_store(&stops, 0);
    atomic_store(&is_answering, is_on != 0);
    return 0;
}

uint32_t terminal_stops(void) { return (uint32_t)atomic_load(&stops); }
