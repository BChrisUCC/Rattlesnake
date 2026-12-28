/* Starts this program a second time: beside this one, to try something out, or in its place. Rattle's library can't do either. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <sched.h>
#include <signal.h>
#include <spawn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern char **environ;

/* On which CPUs the program was let run when it began. The thread that computes is later kept on a few, and a new start would inherit that. */
static cpu_set_t first_cpus;
static int has_first_cpus = 0;
__attribute__((constructor)) static void note_cpus(void) { has_first_cpus = sched_getaffinity(0, sizeof first_cpus, &first_cpus) == 0; }

/* Texts that each end with a zero, as a list with a null at its end. Null if there is none, or no memory. */
static char **listed(const uint8_t *texts, size_t len, size_t *count) {
    *count = 0;
    if (len > 0 && texts[len - 1] != 0) return NULL;
    for (size_t i = 0; i < len; i++) *count += texts[i] == 0;
    char **out = calloc(*count + 1, sizeof(char *));
    const char *text = (const char *)texts;
    for (size_t i = 0; out && i < *count; i++) {
        out[i] = (char *)text;
        text += strlen(text) + 1;
    }
    return out;
}

/* The environment with these variables: `NAME=VALUE` takes the place of the old one, and `NAME` alone takes it away. */
static char **environment(char **changes, size_t count) {
    size_t known = 0, kept = 0;
    while (environ && environ[known]) known++;
    char **out = calloc(known + count + 1, sizeof(char *));
    if (!out) return NULL;
    for (size_t i = 0; i < known; i++) {
        int is_changed = 0;
        for (size_t j = 0; j < count; j++) {
            size_t name = strcspn(changes[j], "=");
            is_changed |= strncmp(environ[i], changes[j], name) == 0 && environ[i][name] == '=';
        }
        if (!is_changed) out[kept++] = environ[i];
    }
    for (size_t j = 0; j < count; j++) if (strchr(changes[j], '=')) out[kept++] = changes[j];
    return out;
}

static int64_t now_ms(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (int64_t)now.tv_sec * 1000 + now.tv_nsec / 1000000;
}

/* Runs this program with other arguments, the first of which is its name, and waits for its end, for at most so many seconds. What it writes goes
   to `out` and `errors`, and what has no room there is dropped. `sizes` gets the bytes of both. Gives its status, 128 and the signal that ended
   it, or an error below 0. */
int32_t watch_run(const uint8_t *words, size_t len, const uint8_t *variables, size_t variables_len, uint8_t *out, size_t out_len, uint8_t *errors,
                  size_t errors_len, uint64_t *sizes, size_t sizes_len, uint32_t seconds) {
    size_t count = 0, changed = 0;
    int pipes[2][2] = {{-1, -1}, {-1, -1}}, error = 0, status = 0, is_late = 0;
    pid_t process = 0;
    if (sizes_len < 2) return -EINVAL;
    sizes[0] = sizes[1] = 0;
    char **arguments = listed(words, len, &count), **changes = listed(variables, variables_len, &changed);
    char **all = arguments && changes ? environment(changes, changed) : NULL;
    if (!all || count == 0) error = EINVAL;
    if (!error && (pipe2(pipes[0], O_CLOEXEC) != 0 || pipe2(pipes[1], O_CLOEXEC) != 0)) error = errno;
    posix_spawn_file_actions_t files;
    posix_spawnattr_t how;
    if (!error && !(error = posix_spawn_file_actions_init(&files))) {
        if (!(error = posix_spawnattr_init(&how))) {
            /* In a group of its own, so that Ctrl+C in the terminal ends the server and not only this. */
            sigset_t usual, none;
            sigemptyset(&none);
            sigemptyset(&usual);
            sigaddset(&usual, SIGPIPE);
            error = posix_spawnattr_setflags(&how, POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETPGROUP);
            if (!error) error = posix_spawnattr_setsigdefault(&how, &usual);
            if (!error) error = posix_spawnattr_setsigmask(&how, &none);
            if (!error) error = posix_spawnattr_setpgroup(&how, 0);
            if (!error) error = posix_spawn_file_actions_addopen(&files, 0, "/dev/null", O_RDONLY, 0);
            if (!error) error = posix_spawn_file_actions_adddup2(&files, pipes[0][1], 1);
            if (!error) error = posix_spawn_file_actions_adddup2(&files, pipes[1][1], 2);
            if (!error) error = posix_spawn_file_actions_addclosefrom_np(&files, 3);
            if (!error) error = posix_spawn(&process, "/proc/self/exe", &files, &how, arguments, all);
            posix_spawnattr_destroy(&how);
        }
        posix_spawn_file_actions_destroy(&files);
    }
    for (int i = 0; i < 2; i++) if (pipes[i][1] >= 0) close(pipes[i][1]);
    if (!error) {
        struct pollfd ends[2] = {{pipes[0][0], POLLIN, 0}, {pipes[1][0], POLLIN, 0}};
        uint8_t *to[2] = {out, errors}, rest[4096];
        size_t room[2] = {out_len, errors_len};
        int64_t end = now_ms() + (int64_t)seconds * 1000;
        while (ends[0].fd >= 0 || ends[1].fd >= 0) {
            int64_t left = end - now_ms();
            if (left <= 0) { is_late = 1; break; }
            int wait_ms = left > 2147483647 ? 2147483647 : (int)left;
            if (poll(ends, 2, wait_ms) < 0 && errno != EINTR) break;
            for (int i = 0; i < 2; i++) {
                if (ends[i].fd < 0 || !ends[i].revents) continue;
                size_t free_bytes = room[i] - (size_t)sizes[i];
                ssize_t got = free_bytes ? read(ends[i].fd, to[i] + sizes[i], free_bytes) : read(ends[i].fd, rest, sizeof rest);
                if (got > 0 && free_bytes) sizes[i] += (uint64_t)got;
                if (got == 0 || (got < 0 && errno != EINTR)) ends[i].fd = -1;
                ends[i].revents = 0;
            }
        }
        /* It closed both a moment before its end, or it is late. */
        while (!is_late && waitpid(process, &status, WNOHANG) == 0) {
            if (now_ms() >= end) is_late = 1; else usleep(2000);
        }
        if (is_late) {
            kill(-process, SIGKILL);
            waitpid(process, &status, 0);
        }
    }
    for (int i = 0; i < 2; i++) if (pipes[i][0] >= 0) close(pipes[i][0]);
    free(arguments);
    free(changes);
    free(all);
    if (error) return -error;
    if (is_late) return -ETIMEDOUT;
    return WIFSIGNALED(status) ? 128 + WTERMSIG(status) : WEXITSTATUS(status);
}

/* Puts this program in its own place, with these arguments, the first of which is its name. The number of the process stays. All files but the input
   and the outputs are closed, which gives the cards back too. Only comes back with an error. */
int32_t watch_again(const uint8_t *words, size_t len, const uint8_t *variables, size_t variables_len) {
    size_t count = 0, changed = 0;
    char **arguments = listed(words, len, &count), **changes = listed(variables, variables_len, &changed);
    char **all = arguments && changes ? environment(changes, changed) : NULL;
    if (!all || count == 0) return -EINVAL;
    if (has_first_cpus) sched_setaffinity(0, sizeof first_cpus, &first_cpus);
    sigset_t none;
    sigemptyset(&none);
    signal(SIGPIPE, SIG_DFL);
    pthread_sigmask(SIG_SETMASK, &none, NULL);
    if (close_range(3, ~0U, CLOSE_RANGE_CLOEXEC) != 0) return -errno;
    /* By its path, if that is still the same file, since Linux names the process after it. */
    char path[4096];
    struct stat own, there;
    ssize_t size = readlink("/proc/self/exe", path, sizeof path - 1);
    if (size > 0) {
        path[size] = 0;
        if (stat("/proc/self/exe", &own) == 0 && stat(path, &there) == 0 && own.st_ino == there.st_ino && own.st_dev == there.st_dev) execve(path, arguments, all);
    }
    execve("/proc/self/exe", arguments, all);
    return -errno;
}
