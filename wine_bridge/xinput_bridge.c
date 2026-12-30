/* A stand-in for Windows' XInput library, for games running under Wine on a Mac.
 *
 * Controller 1 is whatever `coop-player` says it is. Everything stays on this computer: each
 * read asks 127.0.0.1 and waits at most a few milliseconds. If coop-player isn't running, the
 * game simply sees no controller.
 */
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <windows.h>
#include <string.h>

#define PORT 26791
#define WAIT_MS 3
#define KEEP_MS 250 /* reuse the last answer this long if one goes missing */

typedef struct { WORD wButtons; BYTE lt, rt; SHORT lx, ly, rx, ry; } PAD;
typedef struct { DWORD dwPacketNumber; PAD Gamepad; } STATE;
typedef struct { BYTE Type, SubType; WORD Flags; PAD Gamepad; WORD l, r; } CAPS;
typedef struct { BYTE Type, Level; } BATTERY;
#pragma pack(push, 1)
typedef struct { char magic[4]; DWORD number; PAD pad; } REPLY;
#pragma pack(pop)

static CRITICAL_SECTION lock;
static SOCKET sock = INVALID_SOCKET;
static STATE last;
static ULONGLONG last_seen, last_asked;

static void connect_once(void) {
    WSADATA wsa;
    struct sockaddr_in to = {0};
    if (sock != INVALID_SOCKET || WSAStartup(MAKEWORD(2, 2), &wsa)) return;
    sock = socket(AF_INET, SOCK_DGRAM, 0);
    to.sin_family = AF_INET;
    to.sin_port = htons(PORT);
    to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (sock != INVALID_SOCKET && connect(sock, (struct sockaddr *)&to, sizeof to)) {
        closesocket(sock);
        sock = INVALID_SOCKET;
    }
}

static DWORD read_pad(DWORD index, STATE *out) {
    DWORD result = ERROR_DEVICE_NOT_CONNECTED;
    if (!out) return ERROR_BAD_ARGUMENTS;
    memset(out, 0, sizeof *out);
    if (index != 0) return result;
    EnterCriticalSection(&lock);
    ULONGLONG now = GetTickCount64();
    connect_once();
    if (sock != INVALID_SOCKET && (now != last_asked)) {
        REPLY r;
        fd_set set;
        struct timeval wait = {0, WAIT_MS * 1000};
        last_asked = now;
        send(sock, "CPAD", 4, 0);
        for (;;) {
            FD_ZERO(&set);
            FD_SET(sock, &set);
            if (select(0, &set, NULL, NULL, &wait) != 1) break;
            int n = recv(sock, (char *)&r, sizeof r, 0);
            if (n == sizeof r && !memcmp(r.magic, "CPAD", 4)) {
                last.dwPacketNumber = r.number;
                last.Gamepad = r.pad;
                last_seen = GetTickCount64();
            }
            if (n < 0) break;
            wait.tv_usec = 0; /* take the newest answer if several are waiting */
        }
    }
    if (last_seen && now - min(now, last_seen) <= KEEP_MS) {
        *out = last;
        result = ERROR_SUCCESS;
    }
    LeaveCriticalSection(&lock);
    return result;
}

DWORD WINAPI XInputGetState(DWORD index, STATE *out) { return read_pad(index, out); }
DWORD WINAPI XInputGetStateEx(DWORD index, STATE *out) { return read_pad(index, out); }

DWORD WINAPI XInputSetState(DWORD index, void *rumble) {
    STATE s;
    (void)rumble;
    return read_pad(index, &s);
}

DWORD WINAPI XInputGetCapabilities(DWORD index, DWORD flags, CAPS *caps) {
    STATE s;
    DWORD result = read_pad(index, &s);
    (void)flags;
    if (!caps) return ERROR_BAD_ARGUMENTS;
    memset(caps, 0, sizeof *caps);
    if (result == ERROR_SUCCESS) {
        caps->Type = caps->SubType = 1; /* a gamepad */
        caps->Gamepad.wButtons = 0xF3FF;
        caps->Gamepad.lt = caps->Gamepad.rt = 255;
        caps->Gamepad.lx = caps->Gamepad.ly = caps->Gamepad.rx = caps->Gamepad.ry = 32767;
    }
    return result;
}

DWORD WINAPI XInputGetBatteryInformation(DWORD index, BYTE type, BATTERY *out) {
    STATE s;
    (void)type;
    if (!out) return ERROR_BAD_ARGUMENTS;
    out->Type = 1; /* wired */
    out->Level = 3;
    return read_pad(index, &s);
}

DWORD WINAPI XInputGetKeystroke(DWORD index, DWORD reserved, void *out) {
    (void)index, (void)reserved, (void)out;
    return ERROR_EMPTY;
}

void WINAPI XInputEnable(BOOL on) { (void)on; }

BOOL WINAPI DllMain(HINSTANCE self, DWORD why, void *reserved) {
    (void)reserved;
    if (why == DLL_PROCESS_ATTACH) {
        InitializeCriticalSection(&lock);
        DisableThreadLibraryCalls(self);
    }
    return TRUE;
}
