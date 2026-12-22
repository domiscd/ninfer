#pragma once

#ifdef _WIN32
#include <windows.h>

namespace ninfer::supervisor {

// The engine, sidecars and telemetry probe launch from different threads. Passing
// every inheritable handle to CreateProcess would keep a sibling's log pipe open
// until this child exits, blocking its reader and thus the sibling's restart.
inline bool spawn_captured_process(wchar_t* cmd, const wchar_t* cwd, HANDLE& reader,
                                   PROCESS_INFORMATION& process) {
    SIZE_T bytes = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
    if (!bytes) { return false; }
    auto* attrs = static_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(HeapAlloc(GetProcessHeap(), 0, bytes));
    if (!attrs) { return false; }
    if (!InitializeProcThreadAttributeList(attrs, 1, 0, &bytes)) {
        HeapFree(GetProcessHeap(), 0, attrs);
        return false;
    }
    SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE input = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                               &sa, OPEN_EXISTING, 0, nullptr);
    HANDLE writer = nullptr;
    reader = nullptr;
    bool started = false;
    if (input != INVALID_HANDLE_VALUE && CreatePipe(&reader, &writer, &sa, 0)) {
        HANDLE handles[] = {input, writer};
        STARTUPINFOEXW si{};
        si.StartupInfo.cb         = sizeof(si);
        si.StartupInfo.dwFlags    = STARTF_USESTDHANDLES;
        si.StartupInfo.hStdInput  = input;
        si.StartupInfo.hStdOutput = writer;
        si.StartupInfo.hStdError  = writer;
        si.lpAttributeList        = attrs;
        started = SetHandleInformation(reader, HANDLE_FLAG_INHERIT, 0) &&
                  UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                            handles, sizeof(handles), nullptr, nullptr) &&
                  CreateProcessW(nullptr, cmd, nullptr, nullptr, TRUE,
                                 CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT, nullptr,
                                 cwd, &si.StartupInfo, &process);
        CloseHandle(writer);
        if (!started) {
            CloseHandle(reader);
            reader = nullptr;
        }
    }
    if (input != INVALID_HANDLE_VALUE) { CloseHandle(input); }
    DeleteProcThreadAttributeList(attrs);
    HeapFree(GetProcessHeap(), 0, attrs);
    return started;
}

} // namespace ninfer::supervisor
#endif // _WIN32
