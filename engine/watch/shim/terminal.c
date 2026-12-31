/* The terminal: single keys while a line is written or a live view is open, rows that are drawn over, and the usual way at all other times, also after a
 * signal or a crash. */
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
/* `is_raw` is 1 if keys come one by one, and 2 if they only aren't shown. */
static atomic_int is_raw, is_answering, stops, is_ready;
/* What is on the screen that has to go: 1 for rows below the cursor, 2 for the second screen, 4 for colors. */
static atomic_uint drawn, pauses;

static void say(const char *text) {
    ssize_t done = write(2, text, strlen(text));
    (void)done;
}

static void keys_usual(void) {
    int was = atomic_exchange(&is_raw, 0);
    if (!was) return;
    int error = errno;
    if (was == 1) say("\x1b[?2004l");
    /* What was typed unseen shall not reach the shell. */
    else tcflush(0, TCIFLUSH);
    tcsetattr(0, TCSANOW, &usual);
    errno = error;
}

void terminal_restore(void) {
    int error = errno;
    unsigned own = atomic_exchange(&drawn, 0);
    if (own & 4) say("\x1b[0m");
    /* The cursor always stands before the live rows, so all after it can go. */
    if (own & 1) say("\x1b[J\x1b[?2026l\x1b[?25h");
    if (own & 2) say("\x1b[?2026l\x1b[?1049l\x1b[?25h");
    keys_usual();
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

/* Ctrl+Z: the terminal is the shell's until the program goes on, and then what was drawn has to be drawn again. */
static void on_pause(int signal) {
    int error = errno, was_raw = atomic_load(&is_raw);
    unsigned own = atomic_load(&drawn);
    terminal_restore();
    struct sigaction action = {0}, mine;
    action.sa_handler = SIG_DFL;
    sigaction(signal, &action, &mine);
    raise(signal);
    sigset_t only;
    sigemptyset(&only);
    sigaddset(&only, signal);
    /* Here it stops, and here it goes on. */
    pthread_sigmask(SIG_UNBLOCK, &only, 0);
    sigaction(signal, &mine, 0);
    if (was_raw == 1) terminal_raw();
    if (own & 2) {
        say("\x1b[?1049h\x1b[?25l");
        atomic_store(&drawn, 2);
    }
    atomic_fetch_add(&pauses, 1);
    errno = error;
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
    action.sa_handler = on_pause;
    action.sa_flags = SA_RESTART;
    if (sigaction(SIGTSTP, 0, &old)) failed = 1;
    else if (!(old.sa_flags & SA_SIGINFO) && old.sa_handler == SIG_DFL) failed |= sigaction(SIGTSTP, &action, 0) != 0;
    return failed;
}

/* Notes what is on the screen, see `drawn`. */
uint32_t terminal_drawn(uint32_t what) {
    atomic_store(&drawn, what);
    return 0;
}

/* How often the program was stopped and went on. */
uint32_t terminal_pauses(void) { return atomic_load(&pauses); }

/* Stops the program as Ctrl+Z does, where keys come one by one. */
uint32_t terminal_pause(void) { return raise(SIGTSTP) != 0; }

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

/* Whether the terminal is this program's and not that of a shell which runs it behind itself. */
uint32_t terminal_front(void) { return tcgetpgrp(2) == getpgrp(); }

/* Keys aren't shown, but keep their meaning, Ctrl+C too. Only in front, since Linux would stop the program otherwise. 1 if Linux refuses. */
uint32_t terminal_quiet(void) {
    if (atomic_load(&is_raw)) return 0;
    if (tcgetpgrp(0) != getpgrp() || tcgetattr(0, &usual)) return 1;
    struct termios own = usual;
    own.c_lflag &= ~(tcflag_t)ECHO;
    atomic_store(&is_raw, 2);
    if (tcsetattr(0, TCSANOW, &own)) {
        atomic_store(&is_raw, 0);
        return 1;
    }
    return 0;
}

uint32_t terminal_usual(void) {
    keys_usual();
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
