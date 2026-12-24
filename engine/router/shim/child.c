/* Starts, watches and ends the program that runs a model. Everything is checked here, so that no argument can do harm. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

/* `words` are texts that each end with a zero: the program, its arguments, and at last NAME=VALUE for its environment. The program reads
   from `input`, and its errors go to `errors`. Gives its number, or an error below 0. */
int32_t router_start(const uint8_t *words, size_t len, int32_t input, int32_t errors) {
    size_t count = 0, known = 0, name = 0;
    for (size_t i = 0; i < len; i++) count += words[i] == 0;
    if (count < 2 || words[len - 1] != 0) return -EINVAL;
    while (environ && environ[known]) known++;
    char **arguments = calloc(count, sizeof(char *));
    char **variables = calloc(known + 2, sizeof(char *));
    if (!arguments || !variables) {
        free(arguments);
        free(variables);
        return -ENOMEM;
    }
    const char *word = (const char *)words;
    for (size_t i = 0; i + 1 < count; i++) {
        arguments[i] = (char *)word;
        word += strlen(word) + 1;
    }
    /* The new variable takes the place of an old one with its name. */
    while (word[name] && word[name] != '=') name++;
    size_t kept = 0;
    for (size_t i = 0; i < known; i++) {
        if (strncmp(environ[i], word, name) != 0 || environ[i][name] != '=') variables[kept++] = environ[i];
    }
    variables[kept] = (char *)word;

    /* Above 2, so that putting one in its place can't close the other. */
    int from = fcntl(input, F_DUPFD_CLOEXEC, 3), to = fcntl(errors, F_DUPFD_CLOEXEC, 3), process = 0, error = from < 0 || to < 0 ? EBADF : 0;
    posix_spawn_file_actions_t files;
    posix_spawnattr_t how;
    if (!error && !(error = posix_spawn_file_actions_init(&files))) {
        if (!(error = posix_spawnattr_init(&how))) {
            /* This program ignores SIGPIPE and may hold signals back, which a new one would inherit. In a group of its own, Ctrl+C doesn't
               reach it: it ends when its input does, after it has saved its chats. */
            sigset_t usual, none;
            sigemptyset(&none);
            sigemptyset(&usual);
            sigaddset(&usual, SIGPIPE);
            error = posix_spawnattr_setflags(&how, POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETPGROUP);
            if (!error) error = posix_spawnattr_setsigdefault(&how, &usual);
            if (!error) error = posix_spawnattr_setsigmask(&how, &none);
            if (!error) error = posix_spawnattr_setpgroup(&how, 0);
            if (!error) error = posix_spawn_file_actions_adddup2(&files, from, 0);
            if (!error) error = posix_spawn_file_actions_adddup2(&files, to, 2);
            /* Above all the pipe of another child, which would never end if this one held it too. */
            if (!error) error = posix_spawn_file_actions_addclosefrom_np(&files, 3);
            if (!error) error = posix_spawnp(&process, arguments[0], &files, &how, arguments, variables);
            posix_spawnattr_destroy(&how);
        }
        posix_spawn_file_actions_destroy(&files);
    }
    if (from >= 0) close(from);
    if (to >= 0) close(to);
    free(arguments);
    free(variables);
    return error ? -error : process;
}

/* Waits until a program that was started here has ended. Its number stays taken until `router_reap`. */
int32_t router_watch(int32_t process) {
    siginfo_t what;
    if (process <= 1) return -EINVAL;
    while (waitid(P_PID, (id_t)process, &what, WEXITED | WNOWAIT) != 0) {
        if (errno != EINTR) return -errno;
    }
    return 0;
}

/* Frees the number of a program that has ended. Gives its status, or 128 and the signal that ended it, as a shell does. */
int32_t router_reap(int32_t process) {
    int status = 0;
    if (process <= 1) return -EINVAL;
    if (waitpid(process, &status, WNOHANG) != process) return -ECHILD;
    return WIFSIGNALED(status) ? 128 + WTERMSIG(status) : WEXITSTATUS(status);
}

/* Ends a program at once, with all that it has started. */
int32_t router_kill(int32_t process) {
    if (process <= 1) return -EINVAL;
    return kill(-process, SIGKILL) == 0 ? 0 : -errno;
}
