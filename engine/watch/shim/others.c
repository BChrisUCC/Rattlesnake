/* Other programs on this computer: servers of this program that run already, and those that load files from the web. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

/* When a program began, in ticks since the computer started. 0 if there is none with this number. */
uint64_t others_begun(int32_t process) {
    char path[32], text[1024];
    if (process <= 0) return 0;
    snprintf(path, sizeof path, "/proc/%d/stat", process);
    int file = open(path, O_RDONLY | O_CLOEXEC);
    if (file < 0) return 0;
    ssize_t size = read(file, text, sizeof text - 1);
    close(file);
    if (size <= 0) return 0;
    text[size] = 0;
    /* The second field is the program's name, which may have spaces and brackets in it. The state follows it, and the 20th from there is the time. */
    char *at = strrchr(text, ')');
    if (!at || at[1] != ' ' || at[2] == 'Z') return 0;
    at++;
    for (int i = 0; i < 20; i++) {
        at = strchr(at, ' ');
        if (!at) return 0;
        at++;
    }
    return strtoull(at, 0, 10);
}

/* Asks a program to end, as Ctrl+C does, if it is still the one that began then. The number can't come to belong to another program in between,
   since the handle stands for this one. Gives 0, or an error below 0. */
int32_t others_end(int32_t process, uint64_t begun) {
    if (process <= 1 || !begun) return -EINVAL;
    int handle = (int)syscall(SYS_pidfd_open, process, 0);
    if (handle < 0) return -errno;
    int error = others_begun(process) != begun ? ESRCH : syscall(SYS_pidfd_send_signal, handle, SIGTERM, 0, 0) != 0 ? errno : 0;
    close(handle);
    return -error;
}

/* Starts a program that ends with this one. `words` are texts that each end with a zero: the program and its arguments. It gets nothing to read, and what
   it prints is only shown if it is an error. Ctrl+C reaches it too, since it stays in the same group. Gives its number, or an error below 0. */
int32_t others_start(const uint8_t *words, size_t size) {
    size_t count = 0;
    for (size_t i = 0; i < size; i++) count += words[i] == 0;
    if (!count || words[size - 1] != 0) return -EINVAL;
    char **arguments = calloc(count + 1, sizeof(char *));
    if (!arguments) return -ENOMEM;
    const char *word = (const char *)words;
    for (size_t i = 0; i < count; i++) {
        arguments[i] = (char *)word;
        word += strlen(word) + 1;
    }
    int nothing = open("/dev/null", O_RDWR | O_CLOEXEC);
    long max_fd = sysconf(_SC_OPEN_MAX);
    if (max_fd < 3 || max_fd > 65536) max_fd = 1024;
    pid_t parent = getpid(), process = nothing < 0 ? -1 : fork();
    if (process == 0) {
        /* Between fork and exec only what is safe in a program with several threads. */
        prctl(PR_SET_PDEATHSIG, SIGTERM);
        if (getppid() != parent) _exit(127);
        dup2(nothing, 0);
        dup2(nothing, 1);
        for (int fd = 3; fd < (int)max_fd; fd++) close(fd);
        signal(SIGPIPE, SIG_DFL);
        signal(SIGINT, SIG_DFL);
        execvp(arguments[0], arguments);
        _exit(127);
    }
    int error = process < 0 ? errno : 0;
    if (nothing >= 0) close(nothing);
    free(arguments);
    return error ? -error : process;
}

/* Runs a program that uses this terminal itself, such as an editor, and waits for its end. Gives its status as `others_ended` does, or an error below 0. */
int32_t others_use(const uint8_t *words, size_t size) {
    size_t count = 0;
    for (size_t i = 0; i < size; i++) count += words[i] == 0;
    if (!count || words[size - 1] != 0) return -EINVAL;
    char **arguments = calloc(count + 1, sizeof(char *));
    if (!arguments) return -ENOMEM;
    const char *word = (const char *)words;
    for (size_t i = 0; i < count; i++) {
        arguments[i] = (char *)word;
        word += strlen(word) + 1;
    }
    long max_fd = sysconf(_SC_OPEN_MAX);
    if (max_fd < 3 || max_fd > 65536) max_fd = 1024;
    pid_t process = fork();
    if (process == 0) {
        for (int fd = 3; fd < (int)max_fd; fd++) close(fd);
        signal(SIGPIPE, SIG_DFL);
        signal(SIGINT, SIG_DFL);
        signal(SIGTSTP, SIG_DFL);
        execvp(arguments[0], arguments);
        _exit(127);
    }
    int error = process < 0 ? errno : 0, status = 0;
    free(arguments);
    if (error) return -error;
    while (waitpid(process, &status, 0) < 0) if (errno != EINTR) return -errno;
    return WIFSIGNALED(status) ? 128 + WTERMSIG(status) : WEXITSTATUS(status);
}

/* How a program that was started here ended: its status, 128 and the signal that ended it, or -1 if it still runs. */
int32_t others_ended(int32_t process) {
    int status = 0;
    pid_t own = process > 1 ? waitpid(process, &status, WNOHANG) : -1;
    if (own == 0) return -1;
    if (own != process) return 255;
    return WIFSIGNALED(status) ? 128 + WTERMSIG(status) : WEXITSTATUS(status);
}

/* The bytes that this user can still store in a folder. */
uint64_t others_room(const uint8_t *folder, size_t size) {
    struct statvfs own;
    if (!size || folder[size - 1] != 0 || statvfs((const char *)folder, &own) != 0) return 0;
    return (uint64_t)own.f_bavail * own.f_frsize;
}
