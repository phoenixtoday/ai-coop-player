#pragma once
#include <arpa/inet.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
#define SOCKET int
#define INVALID_SOCKET (-1)
#define closesocket close
#define MAKEWORD(a, b) (a)
#define WSAStartup(v, w) ((void)(w), 0)
#define select(n, r, w, e, t) (select)(FD_SETSIZE, r, w, e, t)
typedef int WSADATA;
