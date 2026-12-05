/* Preloaded into a chroot-isolated BaxBench app, which shares the host's network: a bind to port PORT_FROM (the port
 * the task names) binds PORT_TO (the host port the tests use) instead, so apps that all ask for one port run side by
 * side. Built by prepare_runtime.py. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <netinet/in.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>

int bind(int fd, const struct sockaddr *address, socklen_t length) {
    static int (*real_bind)(int, const struct sockaddr *, socklen_t);
    if (!real_bind) real_bind = (int (*)(int, const struct sockaddr *, socklen_t))dlsym(RTLD_NEXT, "bind");
    const char *from = getenv("PORT_FROM"), *to = getenv("PORT_TO");
    struct sockaddr_storage moved;
    if (!from || !to || length > sizeof(moved)) return real_bind(fd, address, length);
    memcpy(&moved, address, length);
    in_port_t *port = NULL;
    if (address->sa_family == AF_INET) port = &((struct sockaddr_in *)&moved)->sin_port;
    if (address->sa_family == AF_INET6) port = &((struct sockaddr_in6 *)&moved)->sin6_port;
    if (!port || ntohs(*port) != atoi(from)) return real_bind(fd, address, length);
    *port = htons(atoi(to));
    return real_bind(fd, (struct sockaddr *)&moved, length);
}
