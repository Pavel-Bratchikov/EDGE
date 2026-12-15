#define _POSIX_C_SOURCE 200809L
#include <limits.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

int main(void)
{
    char executable[PATH_MAX];
    const ssize_t length = readlink("/proc/self/exe", executable, sizeof executable - 1);
    if (length < 0 || (size_t)length == sizeof executable - 1) {
        fputs("Unable to resolve the chess launcher's path.\n", stderr);
        return 1;
    }

    executable[length] = '\0';
    char *filename = strrchr(executable, '/');
    if (filename == NULL) {
        fputs("Unable to locate the offline chess folder.\n", stderr);
        return 1;
    }
    *filename = '\0';

    char script[PATH_MAX];
    const int size = snprintf(script, sizeof script, "%s/start.sh", executable);
    if (size < 0 || (size_t)size >= sizeof script) {
        fputs("The offline chess path is too long.\n", stderr);
        return 1;
    }

    execl(script, script, (char *)NULL);
    perror(script);
    return 1;
}
