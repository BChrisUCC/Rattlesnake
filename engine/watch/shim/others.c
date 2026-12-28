/* Other servers of this program that run on this computer. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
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
