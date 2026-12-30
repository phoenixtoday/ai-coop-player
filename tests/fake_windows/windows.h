/* Just enough of Windows to run the controller bridge as an ordinary Linux or Mac library. */
#pragma once
#include <pthread.h>
#include <stdint.h>
#include <stddef.h>
#include <time.h>
#define WINAPI
#define TRUE 1
#define DLL_PROCESS_ATTACH 1
#define ERROR_SUCCESS 0
#define ERROR_BAD_ARGUMENTS 160
#define ERROR_DEVICE_NOT_CONNECTED 1167
#define ERROR_EMPTY 4306
#define min(a, b) ((a) < (b) ? (a) : (b))
typedef uint32_t DWORD;
typedef uint16_t WORD;
typedef uint8_t BYTE;
typedef int16_t SHORT;
typedef int BOOL;
typedef void *HINSTANCE;
typedef unsigned long long ULONGLONG;
typedef pthread_mutex_t CRITICAL_SECTION;
#define InitializeCriticalSection(l) pthread_mutex_init(l, NULL)
#define EnterCriticalSection pthread_mutex_lock
#define LeaveCriticalSection pthread_mutex_unlock
#define DisableThreadLibraryCalls(x) (void)(x)
static ULONGLONG GetTickCount64(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (ULONGLONG)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}
