/* The report of a crash. A panic ends the program with SIGILL and runs no destructor, and a bad index doesn't even call the panic's hook, so
   the report is written while that signal is handled. Everything it needs is copied here before, and it only makes calls that are allowed then. */
#define _GNU_SOURCE
#include "terminal.h"
#include <errno.h>
#include <fcntl.h>
#include <link.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

enum { LINES = 50, LINE = 500, HEAD = 16384, STATE = 4096, REASON = 600, FOLDER = 3072 };

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static char lines[LINES][LINE + 1];
static atomic_uint noted;
static char folder[FOLDER + 1], head[HEAD + 1], reason[REASON + 1];
/* Two, so that a whole one is there while the other is written. */
static char states[2][STATE + 1];
static atomic_uint state_now;
static atomic_int busy;
static uintptr_t base, code_from, code_to;
static char stack[65536];

static void keep(char *to, size_t room, const uint8_t *from, size_t len) {
    if (len > room) len = room;
    memcpy(to, from, len);
    to[len] = 0;
}

/* One line of the log. The last ones go into the report. */
uint32_t watch_note(const uint8_t *text, size_t len) {
    pthread_mutex_lock(&lock);
    unsigned at = atomic_load(&noted);
    keep(lines[at % LINES], LINE, text, len);
    atomic_store(&noted, at + 1);
    pthread_mutex_unlock(&lock);
    return 0;
}

/* What the cards were doing, as of now. */
uint32_t watch_state(const uint8_t *text, size_t len) {
    pthread_mutex_lock(&lock);
    unsigned other = !atomic_load(&state_now);
    keep(states[other], STATE, text, len);
    atomic_store(&state_now, other);
    pthread_mutex_unlock(&lock);
    return 0;
}

/* Why the program is about to end. */
uint32_t watch_reason(const uint8_t *text, size_t len) {
    pthread_mutex_lock(&lock);
    keep(reason, REASON, text, len);
    pthread_mutex_unlock(&lock);
    return 0;
}

static void put(int file, const char *text, size_t len) {
    while (len > 0) {
        ssize_t count = write(file, text, len);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) return;
        text += count;
        len -= (size_t)count;
    }
}

static void say(int file, const char *text) { put(file, text, strlen(text)); }

/* A number in this base, with at least so many digits. */
static char *number(char *to, uint64_t value, unsigned base_of, unsigned least) {
    char digits[32];
    unsigned count = 0;
    while (value > 0 || count < least || count == 0) {
        digits[count++] = "0123456789abcdef"[value % base_of];
        value /= base_of;
    }
    while (count > 0) *to++ = digits[--count];
    *to = 0;
    return to;
}

/* The time in UTC, such as 20261224T152106Z. gmtime isn't allowed in a signal's handler. */
static void stamp(char *to) {
    struct timespec now = {0};
    clock_gettime(CLOCK_REALTIME, &now);
    int64_t days = now.tv_sec / 86400, left = now.tv_sec % 86400;
    int64_t z = days + 719468, era = z / 146097, doe = z - era * 146097;
    int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365, doy = doe - (365 * yoe + yoe / 4 - yoe / 100), mp = (5 * doy + 2) / 153;
    int64_t month = mp < 10 ? mp + 3 : mp - 9;
    to = number(to, (uint64_t)(yoe + era * 400 + (month <= 2)), 10, 4);
    to = number(to, (uint64_t)month, 10, 2);
    to = number(to, (uint64_t)(doy - (153 * mp + 2) / 5 + 1), 10, 2);
    *to++ = 'T';
    to = number(to, (uint64_t)(left / 3600), 10, 2);
    to = number(to, (uint64_t)(left / 60 % 60), 10, 2);
    to = number(to, (uint64_t)(left % 60), 10, 2);
    *to++ = 'Z';
    *to = 0;
}

/* The lines of a file of Linux that begin with one of these words. */
static void lines_of(int file, const char *path, const char *const *words) {
    static char text[8192];
    int from = open(path, O_RDONLY | O_CLOEXEC);
    if (from < 0) return;
    size_t len = 0;
    for (ssize_t count; len < sizeof text - 1 && (count = read(from, text + len, sizeof text - 1 - len)) > 0;) len += (size_t)count;
    close(from);
    text[len] = 0;
    for (char *line = text; *line;) {
        char *end = strchr(line, '\n');
        size_t own = end ? (size_t)(end - line) : strlen(line);
        for (const char *const *word = words; *word; word++) {
            if (strncmp(line, *word, strlen(*word)) == 0) {
                put(file, line, own);
                say(file, "\n");
            }
        }
        if (!end) return;
        line = end + 1;
    }
}

static int make(char *path) {
    static char part[FOLDER + 1];
    size_t len = strlen(path);
    for (size_t i = 1; i <= len; i++) {
        if (path[i] != '/' && path[i] != 0) continue;
        memcpy(part, path, i);
        part[i] = 0;
        mkdir(part, 0700);
    }
    return 0;
}

/* Writes the report, and gives the length of its path, or 0. */
static size_t report(char *path, size_t room, int signal, uintptr_t at, uintptr_t stack_at) {
    static const char *const own[] = {"VmRSS", "VmHWM", "VmSwap", "Threads", 0}, *const all[] = {"MemTotal", "MemAvailable", "SwapFree", 0};
    char time[32], text[64];
    if (!folder[0]) return 0;
    make(folder);
    stamp(time);
    int file = -1;
    size_t len = 0;
    for (unsigned count = 0; file < 0 && count < 100; count++) {
        if (strlen(folder) + 64 > room) return 0;
        char *to = stpcpy(stpcpy(stpcpy(path, folder), "/rattlenode-crash-"), time);
        if (count > 0) {
            *to++ = '-';
            to = number(to, count + 1, 10, 1);
        }
        to = stpcpy(to, ".txt");
        len = (size_t)(to - path);
        file = open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (file < 0 && errno != EEXIST) return 0;
    }
    if (file < 0) return 0;
    say(file, "rattlenode ended by a mistake of its own or of a card at ");
    say(file, time);
    say(file, ".\nThis has no prompt and no answer.\n\nreason: ");
    say(file, reason[0] ? reason : signal == SIGILL ? "a panic that tells nothing: a bad index, an empty Option, or a number that is too large" : "none is known");
    say(file, "\n");
    if (signal) {
        number(text, (uint64_t)signal, 10, 1);
        say(file, "signal: ");
        say(file, text);
        say(file, signal == SIGILL ? " (a panic)" : signal == SIGTRAP ? " (the stack is full)" : signal == SIGABRT ? " (a library gave up)" : " (a bad address)");
        say(file, "\nplace: 0x");
        number(text, at >= base ? at - base : at, 16, 1);
        say(file, text);
        say(file, " in the program, for addr2line -f -e rattlenode\n");
        /* All panics end in the same place, so what may have called it is told too: the addresses in the program's code that are on the stack. Linux
           copies them, since the stack may end before that many. */
        static uintptr_t words[512];
        struct iovec to = {words, sizeof words}, from = {(void *)stack_at, sizeof words};
        ssize_t got = -1;
        for (; from.iov_len >= 64 && (got = process_vm_readv(getpid(), &to, 1, &from, 1, 0)) <= 0; from.iov_len /= 2) {}
        say(file, "called from, or from one of these:");
        for (unsigned i = 0, count = 0; got > 0 && i < (size_t)got / sizeof *words && count < 24; i++) {
            if (words[i] < code_from || words[i] >= code_to) continue;
            number(text, words[i] - base, 16, 1);
            say(file, " 0x");
            say(file, text);
            count++;
        }
        say(file, "\n");
    }
    say(file, "\n");
    say(file, head);
    say(file, "\n\nmemory of the program and of the computer:\n");
    lines_of(file, "/proc/self/status", own);
    lines_of(file, "/proc/meminfo", all);
    say(file, "\ncards:\n");
    say(file, states[atomic_load(&state_now) & 1]);
    say(file, "\n\nlast lines of the log:\n");
    unsigned end = atomic_load(&noted), from = end > LINES ? end - LINES : 0;
    for (unsigned i = from; i < end; i++) {
        say(file, lines[i % LINES]);
        say(file, "\n");
    }
    close(file);
    return len;
}

static void on_crash(int signal, siginfo_t *what, void *context) {
    (void)what;
    static char path[FOLDER + 128];
    terminal_restore();
    if (!atomic_exchange(&busy, 1)) {
        if (report(path, sizeof path, signal, (uintptr_t)((ucontext_t *)context)->uc_mcontext.gregs[REG_RIP], (uintptr_t)((ucontext_t *)context)->uc_mcontext.gregs[REG_RSP])) {
            say(2, "the program crashed. A report without any prompt is in ");
            say(2, path);
            say(2, "\n");
        }
    } else {
        /* Another thread writes it, and this one would end the program before that is done. */
        struct timespec time = {3, 0};
        nanosleep(&time, 0);
    }
    /* The signal has its usual effect once this returns. */
    struct sigaction usual = {0};
    usual.sa_handler = SIG_DFL;
    sigaction(signal, &usual, 0);
    raise(signal);
}

static int first_object(struct dl_phdr_info *info, size_t size, void *to) {
    (void)size;
    (void)to;
    base = info->dlpi_addr;
    for (int i = 0; i < info->dlpi_phnum; i++) {
        const ElfW(Phdr) *part = &info->dlpi_phdr[i];
        if (part->p_type != PT_LOAD || !(part->p_flags & PF_X)) continue;
        code_from = base + part->p_vaddr;
        code_to = code_from + part->p_memsz;
    }
    return 1;
}

/* From now on, a crash leaves a report in this folder. It begins with `text`. 1 if Linux refuses. */
uint32_t watch_ready(const uint8_t *place, size_t place_len, const uint8_t *text, size_t len) {
    if (place_len > FOLDER) return 1;
    keep(folder, FOLDER, place, place_len);
    keep(head, HEAD, text, len);
    dl_iterate_phdr(first_object, 0);
    /* For a thread whose own stack is full. Only this thread gets one, which is the one that computes. */
    stack_t other = {.ss_sp = stack, .ss_size = sizeof stack};
    sigaltstack(&other, 0);
    struct sigaction action = {0};
    action.sa_sigaction = on_crash;
    action.sa_flags = SA_SIGINFO | SA_ONSTACK;
    sigemptyset(&action.sa_mask);
    static const int all[] = {SIGILL, SIGTRAP, SIGSEGV, SIGBUS, SIGFPE, SIGABRT};
    uint32_t failed = 0;
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) failed |= sigaction(all[i], &action, 0) != 0;
    return failed;
}

/* Writes the report now, for an end without a signal. Gives the length of its path in `path`, or 0. */
uint32_t watch_report(uint8_t *path, size_t room) {
    if (atomic_exchange(&busy, 1)) return 0;
    return (uint32_t)report((char *)path, room, 0, 0, 0);
}
