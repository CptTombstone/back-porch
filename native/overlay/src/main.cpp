#include <windows.h>
#include <dwmapi.h>
#include <d3d11.h>
#include <dxgi1_2.h>
#include <d2d1_1.h>
#include <dwrite.h>
#include <dcomp.h>
#include <wrl/client.h>

#include <json.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <cwctype>
#include <iostream>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

using Microsoft::WRL::ComPtr;
using nlohmann::json;

#define BACKPORCH_STR_IMPL(x) #x
#define BACKPORCH_STR(x) BACKPORCH_STR_IMPL(x)

namespace {

std::string GetOverlayVersion() {
#ifdef OVERLAY_VERSION
    std::string raw = BACKPORCH_STR(OVERLAY_VERSION);
    if (raw.size() >= 2 && raw.front() == '"' && raw.back() == '"') {
        raw = raw.substr(1, raw.size() - 2);
    }
    return raw.empty() ? std::string("dev") : raw;
#else
    return std::string("dev");
#endif
}

// Base logical HUD geometry (DIPs prior to scale & monitor DPI)
constexpr float kBaseCardWidthDip = 420.0f;
constexpr float kEdgeMarginDip = 16.0f;
constexpr float kCardRadiusDip = 7.0f;
constexpr float kCardPadXDip = 14.0f;
constexpr float kCardPadTopDip = 11.0f;
constexpr float kCardPadBottomDip = 11.0f;
constexpr float kMinScale = 0.75f;
constexpr float kMaxScale = 1.75f;
constexpr int kMaxPillRows = 3;

// Custom WM_APP commands posted from stdin reader / console handler to UI thread
constexpr UINT WM_APP_IPC_UPDATE = WM_APP + 1;
constexpr UINT WM_APP_QUIT = WM_APP + 2;

// Win32 timer IDs
constexpr UINT_PTR kTimerTickId = 1;
constexpr UINT_PTR kTimerCloakId = 2;
constexpr UINT_PTR kTimerDeviceRetryId = 3;
constexpr UINT_PTR kTimerZOrderReassertId = 4;
constexpr UINT kZOrderReassertDelayMs = 200;

constexpr wchar_t kWindowClassName[] = L"BackPorchNativeDCompOverlay";

// Centralized Back Porch dark Workbench palette tokens (ui/theme.py & ui/colors.py)
struct Palette {
    static D2D1_COLOR_F FromHex(uint32_t rgb, float alpha = 1.0f) {
        const float r = static_cast<float>((rgb >> 16) & 0xFF) / 255.0f;
        const float g = static_cast<float>((rgb >> 8) & 0xFF) / 255.0f;
        const float b = static_cast<float>(rgb & 0xFF) / 255.0f;
        return D2D1::ColorF(r, g, b, alpha);
    }

    static D2D1_COLOR_F CardBg()         { return FromHex(0x1E1E1E, 0.91f); }
    static D2D1_COLOR_F CardBorder()     { return FromHex(0x38383C, 0.96f); }
    static D2D1_COLOR_F Divider()        { return FromHex(0x2D2D31, 0.95f); }
    static D2D1_COLOR_F BarTrackBg()     { return FromHex(0x1B1B1D, 0.96f); }
    static D2D1_COLOR_F BarTrackBorder() { return FromHex(0x38383C, 0.90f); }

    static D2D1_COLOR_F TextPrimary()    { return FromHex(0xE8E8EA, 1.00f); }
    static D2D1_COLOR_F TextMuted()      { return FromHex(0xA0A0A8, 1.00f); }
    static D2D1_COLOR_F TextSubtle()     { return FromHex(0x76767F, 1.00f); }

    static D2D1_COLOR_F Accent()         { return FromHex(0x2196F3, 1.00f); }
    static D2D1_COLOR_F PositiveFill()   { return FromHex(0x20C997, 1.00f); }
    static D2D1_COLOR_F PositiveBg()     { return FromHex(0x20C997, 0.14f); }
    static D2D1_COLOR_F PositiveBorder() { return FromHex(0x20C997, 0.44f); }
    static D2D1_COLOR_F PositiveText()   { return FromHex(0x5EEAD4, 1.00f); }
    static D2D1_COLOR_F DotOk()          { return FromHex(0x69F0AE, 1.00f); }

    static D2D1_COLOR_F ArmedBg()        { return FromHex(0xF5A623, 0.15f); }
    static D2D1_COLOR_F ArmedBorder()    { return FromHex(0xF5A623, 0.48f); }
    static D2D1_COLOR_F ArmedText()      { return FromHex(0xFCD34D, 1.00f); }
    static D2D1_COLOR_F DotArmed()       { return FromHex(0xFFD54F, 1.00f); }

    static D2D1_COLOR_F CapturingBg()     { return FromHex(0xEF5350, 0.16f); }
    static D2D1_COLOR_F CapturingBorder() { return FromHex(0xEF5350, 0.50f); }
    static D2D1_COLOR_F CapturingText()   { return FromHex(0xFF8A80, 1.00f); }

    static D2D1_COLOR_F NeutralBg()      { return FromHex(0x2D2D30, 0.92f); }
    static D2D1_COLOR_F NeutralBorder()  { return FromHex(0x45454A, 0.95f); }
    static D2D1_COLOR_F NeutralText()    { return FromHex(0xD4D4D8, 1.00f); }

    static D2D1_COLOR_F NvidiaBg()       { return FromHex(0x76B900, 0.17f); }
    static D2D1_COLOR_F NvidiaBorder()   { return FromHex(0x76B900, 0.48f); }
    static D2D1_COLOR_F NvidiaText()     { return FromHex(0xA3E635, 1.00f); }

    static D2D1_COLOR_F E2EHighlight()   { return FromHex(0x34D399, 1.00f); }
};

enum class Corner {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
};

struct Config {
    int monitorIndex = 0;
    Corner corner = Corner::TopLeft;
    float scale = 1.0f;
    bool demoMode = false;
    bool demoWarning = false;
    double tickHz = 0.0;
    double cloakToggleSec = 0.0;
    bool noLayered = false;
    bool listMonitors = false;
    bool showVersion = false;
    bool showHelp = false;
};

struct MonitorEntry {
    HMONITOR handle = nullptr;
    RECT rect{};
    UINT dpi = 96;
    bool isPrimary = false;
    std::wstring name;
};

struct PillSpec {
    std::wstring text;
    D2D1_COLOR_F bg = Palette::NeutralBg();
    D2D1_COLOR_F border = Palette::NeutralBorder();
    D2D1_COLOR_F fg = Palette::NeutralText();
};

struct SourceSpec {
    std::wstring label;
    std::wstring state;
    D2D1_COLOR_F color = Palette::TextMuted();
};

struct ProgressSpec {
    std::wstring mode = L"none"; // "none" | "osltt" | "presentmon"
    int current = 0;
    int total = 0;
    float fraction = 0.0f;
    std::wstring label;
    std::wstring sublabel;
    D2D1_COLOR_F color = Palette::PositiveFill();
};

struct StatSpec {
    std::wstring label;
    std::wstring value;
    D2D1_COLOR_F color = Palette::TextPrimary();
};

struct WarningSpec {
    std::wstring text;
    D2D1_COLOR_F bg = Palette::FromHex(0x362812, 0.92f);
    D2D1_COLOR_F border = Palette::FromHex(0xF5A623, 0.50f);
    D2D1_COLOR_F fg = Palette::ArmedText();
};

struct HudPayload {
    std::wstring title = L"Back Porch";
    std::wstring status = L"IDLE";
    D2D1_COLOR_F statusBg = Palette::NeutralBg();
    D2D1_COLOR_F statusBorder = Palette::NeutralBorder();
    D2D1_COLOR_F statusFg = Palette::NeutralText();
    D2D1_COLOR_F statusDot = Palette::TextMuted();

    std::vector<PillSpec> pills;
    std::vector<SourceSpec> sources;
    ProgressSpec progress;
    std::optional<WarningSpec> warning;
    std::vector<StatSpec> stats;
};

struct PendingIpcUpdate {
    bool hasConfig = false;
    std::optional<int> monitorIndex;
    std::optional<Corner> corner;
    std::optional<float> scale;
    std::optional<bool> visible;

    bool hasState = false;
    HudPayload state;
};

std::atomic<HWND> g_overlayHwnd{nullptr};

BOOL WINAPI ConsoleCtrlHandler(DWORD ctrlType) {
    switch (ctrlType) {
    case CTRL_C_EVENT:
    case CTRL_BREAK_EVENT:
    case CTRL_CLOSE_EVENT: {
        HWND hwnd = g_overlayHwnd.load(std::memory_order_acquire);
        if (hwnd) {
            PostMessageW(hwnd, WM_APP_QUIT, 0, 0);
        }
        return TRUE;
    }
    default:
        return FALSE;
    }
}

std::wstring Utf8ToWide(const std::string& utf8) {
    if (utf8.empty()) return {};
    const int needed = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
    if (needed <= 0) return {};
    std::wstring out(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), out.data(), needed);
    return out;
}

std::string WideToUtf8(const std::wstring& wide) {
    if (wide.empty()) return {};
    const int needed = WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()),
                                           nullptr, 0, nullptr, nullptr);
    if (needed <= 0) return {};
    std::string out(static_cast<size_t>(needed), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()),
                        out.data(), needed, nullptr, nullptr);
    return out;
}

std::string TrimAscii(const std::string& input) {
    size_t start = 0;
    while (start < input.size() &&
           (input[start] == ' ' || input[start] == '\t' || input[start] == '\r' || input[start] == '\n')) {
        ++start;
    }
    size_t end = input.size();
    while (end > start &&
           (input[end - 1] == ' ' || input[end - 1] == '\t' || input[end - 1] == '\r' || input[end - 1] == '\n')) {
        --end;
    }
    return input.substr(start, end - start);
}

std::string LowerAscii(std::string s) {
    for (char& ch : s) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    return s;
}

bool ParseCornerString(const std::string& raw, Corner& outCorner) {
    const std::string v = LowerAscii(TrimAscii(raw));
    if (v == "tl") { outCorner = Corner::TopLeft; return true; }
    if (v == "tr") { outCorner = Corner::TopRight; return true; }
    if (v == "bl") { outCorner = Corner::BottomLeft; return true; }
    if (v == "br") { outCorner = Corner::BottomRight; return true; }
    return false;
}

int HexNibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

D2D1_COLOR_F ParseColor(const std::string& raw, D2D1_COLOR_F fallback) {
    const std::string s = TrimAscii(raw);
    if (s.empty()) return fallback;

    if (s[0] == '#') {
        const std::string h = s.substr(1);
        auto byteAt = [&](size_t idx) -> int {
            const int hi = HexNibble(h[idx]);
            const int lo = HexNibble(h[idx + 1]);
            return (hi >= 0 && lo >= 0) ? ((hi << 4) | lo) : -1;
        };
        if (h.size() == 3) {
            const int r = HexNibble(h[0]);
            const int g = HexNibble(h[1]);
            const int b = HexNibble(h[2]);
            if (r >= 0 && g >= 0 && b >= 0) {
                return D2D1::ColorF((r * 17) / 255.0f, (g * 17) / 255.0f, (b * 17) / 255.0f, 1.0f);
            }
        } else if (h.size() == 6 || h.size() == 8) {
            const int r = byteAt(0);
            const int g = byteAt(2);
            const int b = byteAt(4);
            const int a = (h.size() == 8) ? byteAt(6) : 255;
            if (r >= 0 && g >= 0 && b >= 0 && a >= 0) {
                return D2D1::ColorF(r / 255.0f, g / 255.0f, b / 255.0f, a / 255.0f);
            }
        }
        return fallback;
    }

    const std::string low = LowerAscii(s);
    if (low.rfind("rgba(", 0) == 0 || low.rfind("rgb(", 0) == 0) {
        const size_t open = low.find('(');
        const size_t close = low.rfind(')');
        if (open != std::string::npos && close != std::string::npos && close > open) {
            float r = 0.0f, g = 0.0f, b = 0.0f, a = 1.0f;
            const std::string inner = low.substr(open + 1, close - open - 1);
            const int parsed = sscanf_s(inner.c_str(), " %f , %f , %f , %f", &r, &g, &b, &a);
            if (parsed >= 3) {
                if (parsed == 3) a = 1.0f;
                return D2D1::ColorF(
                    std::clamp(r / 255.0f, 0.0f, 1.0f),
                    std::clamp(g / 255.0f, 0.0f, 1.0f),
                    std::clamp(b / 255.0f, 0.0f, 1.0f),
                    std::clamp(a, 0.0f, 1.0f));
            }
        }
    }

    return fallback;
}

D2D1_COLOR_F WithAlpha(D2D1_COLOR_F c, float alpha) {
    c.a = std::clamp(alpha, 0.0f, 1.0f);
    return c;
}

UINT QueryMonitorDpi(HMONITOR hMonitor) {
    // Dynamic lookup of Shcore!GetDpiForMonitor avoids linking Shcore.lib while reporting exact per-monitor DPI.
    using GetDpiForMonitorFn = HRESULT(WINAPI*)(HMONITOR, int, UINT*, UINT*);
    static GetDpiForMonitorFn pGetDpiForMonitor = []() -> GetDpiForMonitorFn {
        HMODULE hMod = LoadLibraryW(L"shcore.dll");
        if (!hMod) return nullptr;
        return reinterpret_cast<GetDpiForMonitorFn>(GetProcAddress(hMod, "GetDpiForMonitor"));
    }();

    if (pGetDpiForMonitor) {
        UINT dpiX = 96;
        UINT dpiY = 96;
        if (SUCCEEDED(pGetDpiForMonitor(hMonitor, 0 /* MDT_EFFECTIVE_DPI */, &dpiX, &dpiY)) && dpiX > 0) {
            return dpiX;
        }
    }
    const UINT sysDpi = GetDpiForSystem();
    return (sysDpi > 0) ? sysDpi : 96;
}

std::wstring FriendlyMonitorName(const MONITORINFOEXW& info) {
    DISPLAY_DEVICEW dd{};
    dd.cb = sizeof(dd);
    if (EnumDisplayDevicesW(info.szDevice, 0, &dd, 0)) {
        if (dd.DeviceString[0] != L'\0') {
            return std::wstring(dd.DeviceString);
        }
    }
    std::wstring dev(info.szDevice);
    constexpr wchar_t kPrefix[] = L"\\\\.\\";
    if (dev.rfind(kPrefix, 0) == 0) {
        dev = dev.substr(4);
    }
    return dev.empty() ? L"Display" : dev;
}

BOOL CALLBACK MonitorEnumProc(HMONITOR hMonitor, HDC, LPRECT, LPARAM lParam) {
    auto* list = reinterpret_cast<std::vector<MonitorEntry>*>(lParam);
    MONITORINFOEXW info{};
    info.cbSize = sizeof(info);
    if (GetMonitorInfoW(hMonitor, &info)) {
        MonitorEntry entry{};
        entry.handle = hMonitor;
        entry.rect = info.rcMonitor;
        entry.dpi = QueryMonitorDpi(hMonitor);
        entry.isPrimary = (info.dwFlags & MONITORINFOF_PRIMARY) != 0;
        entry.name = FriendlyMonitorName(info);
        list->push_back(std::move(entry));
    }
    return TRUE;
}

std::vector<MonitorEntry> EnumerateMonitors() {
    std::vector<MonitorEntry> monitors;
    EnumDisplayMonitors(nullptr, nullptr, MonitorEnumProc, reinterpret_cast<LPARAM>(&monitors));

    // Primary monitor is always index 0; others sorted left-to-right, top-to-bottom.
    std::sort(monitors.begin(), monitors.end(), [](const MonitorEntry& a, const MonitorEntry& b) {
        if (a.isPrimary != b.isPrimary) return a.isPrimary;
        if (a.rect.left != b.rect.left) return a.rect.left < b.rect.left;
        return a.rect.top < b.rect.top;
    });
    return monitors;
}

void WriteStdoutUtf8(const std::string& text) {
    if (text.empty()) return;
    if (std::fwrite(text.data(), 1, text.size(), stdout) == text.size()) {
        std::fflush(stdout);
        return;
    }
    HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
    if (hOut && hOut != INVALID_HANDLE_VALUE) {
        DWORD written = 0;
        WriteFile(hOut, text.data(), static_cast<DWORD>(text.size()), &written, nullptr);
    }
}

void PrintMonitorsJson() {
    const auto monitors = EnumerateMonitors();
    json arr = json::array();
    for (size_t i = 0; i < monitors.size(); ++i) {
        const auto& m = monitors[i];
        arr.push_back({
            {"index", static_cast<int>(i)},
            {"name", WideToUtf8(m.name)},
            {"width", static_cast<int>(m.rect.right - m.rect.left)},
            {"height", static_cast<int>(m.rect.bottom - m.rect.top)},
            {"dpi", static_cast<int>(m.dpi)},
            {"primary", m.isPrimary},
        });
    }
    WriteStdoutUtf8(arr.dump() + "\n");
}

void PrintUsage() {
    WriteStdoutUtf8(
        "Back Porch Native DirectComposition Overlay (Phase 2 JSON IPC)\n"
        "\n"
        "Usage:\n"
        "  backporch-overlay.exe [options]\n"
        "\n"
        "Options:\n"
        "  --list-monitors         Print connected monitors as JSON array and exit\n"
        "  --monitor <int>         Monitor index (0 = primary, default: 0)\n"
        "  --corner <tl|tr|bl|br>  Screen corner with 16 DIP margin (default: tl)\n"
        "  --scale <float>         UI scale factor 0.75..1.75 (default: 1.0)\n"
        "  --demo                  Run standalone Workbench demo card (for MPO tests)\n"
        "  --demo-warning          Preview demo card with amber MPO fallback warning\n"
        "  --tick-hz <float>       Demo update rate in Hz (implies --demo; 0 = static)\n"
        "  --cloak-toggle <float>  Auto-toggle DWMWA_CLOAK every N seconds (default: off)\n"
        "  --no-layered            Omit WS_EX_LAYERED for MPO A/B diagnostics\n"
        "  --version               Print overlay release version and exit\n"
        "  --help, -h              Show this usage message and exit\n"
        "\n"
        "Stdin IPC (newline-delimited JSON; auto-exits on EOF):\n"
        "  {\"type\":\"config\",\"monitor\":0,\"corner\":\"tl\",\"scale\":1.15,\"visible\":true}\n"
        "  {\"type\":\"state\",\"visible\":true,\"header\":{...},\"pills\":[...],\"sources\":[...],\"progress\":{...},\"stats\":[...]}\n"
        "  {\"type\":\"quit\"}\n"
        "  (Plain commands: show | hide | quit)\n");
}

bool ParseDoubleArg(const wchar_t* text, double& outVal) {
    if (!text || !*text) return false;
    wchar_t* endPtr = nullptr;
    const double val = std::wcstod(text, &endPtr);
    if (endPtr == text || *endPtr != L'\0' || !std::isfinite(val)) return false;
    outVal = val;
    return true;
}

bool ParseIntArg(const wchar_t* text, int& outVal) {
    if (!text || !*text) return false;
    wchar_t* endPtr = nullptr;
    const long val = std::wcstol(text, &endPtr, 10);
    if (endPtr == text || *endPtr != L'\0') return false;
    outVal = static_cast<int>(val);
    return true;
}

bool ParseArgs(int argc, wchar_t** argv, Config& cfg) {
    bool tickExplicit = false;
    for (int i = 1; i < argc; ++i) {
        std::wstring arg = argv[i];
        if (arg == L"--help" || arg == L"-h" || arg == L"/?") {
            cfg.showHelp = true;
            return true;
        } else if (arg == L"--list-monitors") {
            cfg.listMonitors = true;
            return true;
        } else if (arg == L"--version") {
            cfg.showVersion = true;
            return true;
        } else if (arg == L"--demo") {
            cfg.demoMode = true;
        } else if (arg == L"--demo-warning") {
            cfg.demoMode = true;
            cfg.demoWarning = true;
        } else if (arg == L"--no-layered") {
            cfg.noLayered = true;
        } else if (arg == L"--monitor") {
            if (i + 1 >= argc || !ParseIntArg(argv[++i], cfg.monitorIndex) || cfg.monitorIndex < 0) {
                std::fwprintf(stderr, L"Error: --monitor requires a non-negative integer.\n");
                return false;
            }
        } else if (arg == L"--corner") {
            if (i + 1 >= argc) {
                std::fwprintf(stderr, L"Error: --corner requires one of: tl, tr, bl, br.\n");
                return false;
            }
            if (!ParseCornerString(WideToUtf8(argv[++i]), cfg.corner)) {
                std::fwprintf(stderr, L"Error: invalid --corner (expected tl|tr|bl|br).\n");
                return false;
            }
        } else if (arg == L"--scale") {
            double sc = 1.0;
            if (i + 1 >= argc || !ParseDoubleArg(argv[++i], sc) || sc <= 0.0) {
                std::fwprintf(stderr, L"Error: --scale requires a positive number.\n");
                return false;
            }
            cfg.scale = std::clamp(static_cast<float>(sc), kMinScale, kMaxScale);
        } else if (arg == L"--tick-hz") {
            if (i + 1 >= argc || !ParseDoubleArg(argv[++i], cfg.tickHz) || cfg.tickHz < 0.0) {
                std::fwprintf(stderr, L"Error: --tick-hz requires a number >= 0.\n");
                return false;
            }
            cfg.demoMode = true;
            tickExplicit = true;
        } else if (arg == L"--cloak-toggle") {
            if (i + 1 >= argc || !ParseDoubleArg(argv[++i], cfg.cloakToggleSec) || cfg.cloakToggleSec < 0.0) {
                std::fwprintf(stderr, L"Error: --cloak-toggle requires a number >= 0.\n");
                return false;
            }
        } else {
            std::fwprintf(stderr, L"Error: unknown argument '%ls'.\n", arg.c_str());
            return false;
        }
    }
    if (cfg.demoMode && !tickExplicit) {
        cfg.tickHz = 1.0;
    }
    return true;
}

HudPayload MakeDemoPayload(int shots, bool capturing, double gmMs, double p99Ms, double e2eMs, bool withWarning) {
    HudPayload p{};
    p.title = L"#145 Star Citizen \u2014 Baseline";
    p.status = capturing ? L"CAPTURING" : L"ARMED";
    p.statusBg = capturing ? Palette::CapturingBg() : Palette::ArmedBg();
    p.statusBorder = capturing ? Palette::CapturingBorder() : Palette::ArmedBorder();
    p.statusFg = capturing ? Palette::CapturingText() : Palette::ArmedText();
    p.statusDot = capturing ? Palette::CapturingText() : Palette::DotArmed();

    p.pills = {
        {L"Orison Rooftop", Palette::FromHex(0x29B6F6, 0.14f), Palette::FromHex(0x29B6F6, 0.42f), Palette::FromHex(0x7DD3FC)},
        {L"DLSS-SR Quality", Palette::NvidiaBg(), Palette::NvidiaBorder(), Palette::NvidiaText()},
        {L"Run 2/4", Palette::NeutralBg(), Palette::NeutralBorder(), Palette::NeutralText()},
    };

    p.sources = {
        {L"PM Bridge", L"Ready", Palette::DotOk()},
        {L"OSLTT", L"Ready", Palette::DotOk()},
    };

    wchar_t shotLbl[64]{};
    std::swprintf(shotLbl, std::size(shotLbl), L"%d / 50 shots", shots);
    wchar_t subLbl[96]{};
    std::swprintf(subLbl, std::size(subLbl), L"Last E2E: %.1f ms (0 rejected)", e2eMs);

    p.progress.mode = L"osltt";
    p.progress.current = shots;
    p.progress.total = 50;
    p.progress.fraction = std::clamp(static_cast<float>(shots) / 50.0f, 0.0f, 1.0f);
    p.progress.label = shotLbl;
    p.progress.sublabel = subLbl;
    p.progress.color = Palette::PositiveFill();

    if (withWarning) {
        WarningSpec w{};
        w.text = L"MPO FALLBACK: Composed: Flip \u2014 check bpc / background apps";
        p.warning = std::move(w);
    }

    wchar_t gmBuf[32]{}, p99Buf[32]{}, e2eBuf[32]{};
    std::swprintf(gmBuf, std::size(gmBuf), L"%.2f ms", gmMs);
    std::swprintf(p99Buf, std::size(p99Buf), L"%.2f ms", p99Ms);
    std::swprintf(e2eBuf, std::size(e2eBuf), L"%.1f ms", e2eMs);

    p.stats = {
        {L"GEOMEAN", gmBuf, Palette::TextPrimary()},
        {L"P99", p99Buf, Palette::TextPrimary()},
        {L"E2E", e2eBuf, Palette::E2EHighlight()},
        {
            L"PRESENT",
            withWarning ? L"Composed: Flip" : L"HW Indep. Flip",
            withWarning ? Palette::ArmedText() : Palette::PositiveText(),
        },
    };
    return p;
}

HudPayload ParseStateJson(const json& j) {
    HudPayload p{};

    if (j.contains("header") && j["header"].is_object()) {
        const auto& h = j["header"];
        if (h.contains("title") && h["title"].is_string()) {
            p.title = Utf8ToWide(h["title"].get<std::string>());
        }
        if (h.contains("status") && h["status"].is_string()) {
            p.status = Utf8ToWide(h["status"].get<std::string>());
        }
        if (h.contains("status_bg") && h["status_bg"].is_string()) {
            p.statusBg = ParseColor(h["status_bg"].get<std::string>(), p.statusBg);
        }
        if (h.contains("status_fg") && h["status_fg"].is_string()) {
            p.statusFg = ParseColor(h["status_fg"].get<std::string>(), p.statusFg);
            p.statusBorder = WithAlpha(p.statusFg, 0.48f);
            p.statusDot = p.statusFg;
        }
        if (h.contains("status_border") && h["status_border"].is_string()) {
            p.statusBorder = ParseColor(h["status_border"].get<std::string>(), p.statusBorder);
        }
        if (h.contains("status_dot") && h["status_dot"].is_string()) {
            p.statusDot = ParseColor(h["status_dot"].get<std::string>(), p.statusDot);
        }
    }

    if (j.contains("pills") && j["pills"].is_array()) {
        for (const auto& item : j["pills"]) {
            if (!item.is_object()) continue;
            if (!item.contains("text") || !item["text"].is_string()) continue;
            const std::string txt = item["text"].get<std::string>();
            if (txt.empty()) continue;
            PillSpec pill{};
            pill.text = Utf8ToWide(txt);
            if (item.contains("bg") && item["bg"].is_string()) {
                pill.bg = ParseColor(item["bg"].get<std::string>(), pill.bg);
            }
            if (item.contains("border") && item["border"].is_string()) {
                pill.border = ParseColor(item["border"].get<std::string>(), pill.border);
            }
            if (item.contains("fg") && item["fg"].is_string()) {
                pill.fg = ParseColor(item["fg"].get<std::string>(), pill.fg);
            }
            p.pills.push_back(std::move(pill));
        }
    }

    if (j.contains("sources") && j["sources"].is_array()) {
        for (const auto& item : j["sources"]) {
            if (!item.is_object()) continue;
            SourceSpec src{};
            if (item.contains("label") && item["label"].is_string()) {
                src.label = Utf8ToWide(item["label"].get<std::string>());
            }
            if (item.contains("state") && item["state"].is_string()) {
                src.state = Utf8ToWide(item["state"].get<std::string>());
            }
            if (item.contains("color") && item["color"].is_string()) {
                src.color = ParseColor(item["color"].get<std::string>(), src.color);
            }
            if (!src.label.empty() || !src.state.empty()) {
                p.sources.push_back(std::move(src));
            }
        }
    }

    if (j.contains("progress") && j["progress"].is_object()) {
        const auto& pr = j["progress"];
        if (pr.contains("mode") && pr["mode"].is_string()) {
            p.progress.mode = Utf8ToWide(LowerAscii(pr["mode"].get<std::string>()));
        }
        if (pr.contains("current") && pr["current"].is_number()) {
            p.progress.current = pr["current"].get<int>();
        }
        if (pr.contains("total") && pr["total"].is_number()) {
            p.progress.total = pr["total"].get<int>();
        }
        if (pr.contains("fraction") && pr["fraction"].is_number()) {
            p.progress.fraction = std::clamp(pr["fraction"].get<float>(), 0.0f, 1.0f);
        } else if (p.progress.total > 0) {
            p.progress.fraction = std::clamp(
                static_cast<float>(p.progress.current) / static_cast<float>(p.progress.total),
                0.0f,
                1.0f);
        }
        if (pr.contains("label") && pr["label"].is_string()) {
            p.progress.label = Utf8ToWide(pr["label"].get<std::string>());
        }
        if (pr.contains("sublabel") && pr["sublabel"].is_string()) {
            p.progress.sublabel = Utf8ToWide(pr["sublabel"].get<std::string>());
        }
        if (pr.contains("color") && pr["color"].is_string()) {
            p.progress.color = ParseColor(pr["color"].get<std::string>(), p.progress.color);
        } else if (p.progress.mode == L"presentmon") {
            p.progress.color = Palette::Accent();
        }
    }

    if (j.contains("warning") && j["warning"].is_object()) {
        const auto& wj = j["warning"];
        if (wj.contains("text") && wj["text"].is_string()) {
            const std::string wtxt = TrimAscii(wj["text"].get<std::string>());
            if (!wtxt.empty()) {
                WarningSpec w{};
                w.text = Utf8ToWide(wtxt);
                if (wj.contains("bg") && wj["bg"].is_string()) {
                    w.bg = ParseColor(wj["bg"].get<std::string>(), w.bg);
                }
                if (wj.contains("border") && wj["border"].is_string()) {
                    w.border = ParseColor(wj["border"].get<std::string>(), w.border);
                }
                if (wj.contains("fg") && wj["fg"].is_string()) {
                    w.fg = ParseColor(wj["fg"].get<std::string>(), w.fg);
                }
                p.warning = std::move(w);
            }
        }
    }

    if (j.contains("stats") && j["stats"].is_array()) {
        for (const auto& item : j["stats"]) {
            if (!item.is_object()) continue;
            StatSpec st{};
            if (item.contains("label") && item["label"].is_string()) {
                st.label = Utf8ToWide(item["label"].get<std::string>());
            }
            if (item.contains("value") && item["value"].is_string()) {
                st.value = Utf8ToWide(item["value"].get<std::string>());
            }
            if (item.contains("value_color") && item["value_color"].is_string()) {
                st.color = ParseColor(item["value_color"].get<std::string>(), st.color);
            } else if (item.contains("color") && item["color"].is_string()) {
                st.color = ParseColor(item["color"].get<std::string>(), st.color);
            }
            if (!st.label.empty() || !st.value.empty()) {
                p.stats.push_back(std::move(st));
                if (p.stats.size() >= 4) break;
            }
        }
    }

    return p;
}

class OverlayApp {
public:
    explicit OverlayApp(const Config& config)
        : m_config(config), m_monitorIndex(config.monitorIndex), m_corner(config.corner), m_scale(config.scale) {
        if (m_config.demoMode) {
            m_payload = MakeDemoPayload(
                m_demoShots,
                m_config.tickHz > 0.0,
                10.75,
                17.82,
                24.1,
                m_config.demoWarning);
            m_cloaked = false;
        } else {
            m_payload.title = L"Back Porch";
            m_payload.status = L"IDLE";
            // Start cloaked in JSON IPC mode until first config/state makes us visible
            m_cloaked = true;
        }
    }

    ~OverlayApp() {
        UninstallForegroundHook();
        CleanupTimers();
        ReleaseDeviceResources();
        if (m_hwnd) {
            g_overlayHwnd.store(nullptr, std::memory_order_release);
            DestroyWindow(m_hwnd);
            m_hwnd = nullptr;
        }
    }

    bool Initialize(HINSTANCE hInstance) {
        m_hInstance = hInstance;

        if (!SelectMonitor(m_monitorIndex)) {
            std::fwprintf(stderr, L"Error: no display monitors detected.\n");
            return false;
        }

        if (!CreateDeviceIndependentResources()) {
            return false;
        }

        if (!CreateOverlayWindow()) {
            return false;
        }

        if (!CreateDeviceResources()) {
            return false;
        }

        // Compute initial tight bounds and render initial frame
        UpdateGeometryAndRender(/*forceRender=*/true);

        // Reveal window without stealing focus; apply initial cloak state
        SetCloaked(m_cloaked, /*renderIfDirty=*/false);
        ShowWindow(m_hwnd, SW_SHOWNOACTIVATE);

        ConfigureTimers();
        InstallForegroundHook();
        return true;
    }

    HWND GetHwnd() const { return m_hwnd; }

    void EnqueueConfig(std::optional<int> monIdx, std::optional<Corner> corner,
                       std::optional<float> scale, std::optional<bool> visible) {
        {
            std::lock_guard<std::mutex> lock(m_ipcMutex);
            m_pending.hasConfig = true;
            if (monIdx.has_value()) m_pending.monitorIndex = monIdx;
            if (corner.has_value()) m_pending.corner = corner;
            if (scale.has_value()) m_pending.scale = std::clamp(*scale, kMinScale, kMaxScale);
            if (visible.has_value()) m_pending.visible = visible;
        }
        if (m_hwnd) {
            PostMessageW(m_hwnd, WM_APP_IPC_UPDATE, 0, 0);
        }
    }

    void EnqueueState(HudPayload&& payload, std::optional<bool> visible) {
        {
            std::lock_guard<std::mutex> lock(m_ipcMutex);
            m_pending.hasState = true;
            m_pending.state = std::move(payload);
            if (visible.has_value()) {
                m_pending.hasConfig = true;
                m_pending.visible = visible;
            }
        }
        if (m_hwnd) {
            PostMessageW(m_hwnd, WM_APP_IPC_UPDATE, 0, 0);
        }
    }

    int RunMessageLoop() {
        MSG msg{};
        while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        return static_cast<int>(msg.wParam);
    }

private:
    struct PlacedPill {
        float x = 0.0f;
        float y = 0.0f;
        float w = 0.0f;
        PillSpec spec;
    };

    struct PlacedSource {
        float x = 0.0f;
        float y = 0.0f;
        float w = 0.0f;
        SourceSpec spec;
    };

    struct LayoutPlan {
        float baseWidth = kBaseCardWidthDip;
        float baseHeight = 46.0f;
        float headerY = kCardPadTopDip;
        bool hasPills = false;
        std::vector<PlacedPill> pills;
        bool hasSources = false;
        float sourcesDividerY = -1.0f;
        std::vector<PlacedSource> sources;
        bool hasProgress = false;
        float progressDividerY = -1.0f;
        float progressLabelY = 0.0f;
        float progressBarY = 0.0f;
        bool hasWarning = false;
        float warningY = 0.0f;
        bool hasStats = false;
        float statsDividerY = -1.0f;
        float statsY = 0.0f;
    };

    bool SelectMonitor(int requestedIndex) {
        auto monitors = EnumerateMonitors();
        if (monitors.empty()) {
            return false;
        }
        if (requestedIndex < 0 || requestedIndex >= static_cast<int>(monitors.size())) {
            m_monitorIndex = 0;
            m_monitor = monitors[0];
        } else {
            m_monitorIndex = requestedIndex;
            m_monitor = monitors[static_cast<size_t>(requestedIndex)];
        }
        m_dpi = (m_monitor.dpi > 0) ? m_monitor.dpi : 96;
        return true;
    }

    void ComputeTargetWindowRect(float baseH, int& outX, int& outY, UINT& outW, UINT& outH) const {
        const float dpiScale = static_cast<float>(m_dpi) / 96.0f;
        const float totalScale = dpiScale * m_scale;
        outW = static_cast<UINT>(std::max(1L, std::lround(kBaseCardWidthDip * totalScale)));
        outH = static_cast<UINT>(std::max(1L, std::lround(baseH * totalScale)));
        const int margin = static_cast<int>(std::max(0L, std::lround(kEdgeMarginDip * dpiScale)));

        const RECT& mr = m_monitor.rect;
        switch (m_corner) {
        case Corner::TopLeft:
            outX = mr.left + margin;
            outY = mr.top + margin;
            break;
        case Corner::TopRight:
            outX = mr.right - static_cast<int>(outW) - margin;
            outY = mr.top + margin;
            break;
        case Corner::BottomLeft:
            outX = mr.left + margin;
            outY = mr.bottom - static_cast<int>(outH) - margin;
            break;
        case Corner::BottomRight:
            outX = mr.right - static_cast<int>(outW) - margin;
            outY = mr.bottom - static_cast<int>(outH) - margin;
            break;
        }
    }

    bool CreateOverlayWindow() {
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.lpfnWndProc = StaticWndProc;
        wc.hInstance = m_hInstance;
        wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        wc.lpszClassName = kWindowClassName;

        if (!RegisterClassExW(&wc)) {
            const DWORD err = GetLastError();
            if (err != ERROR_CLASS_ALREADY_EXISTS) {
                std::fwprintf(stderr, L"Error: RegisterClassExW failed (0x%08lX).\n", err);
                return false;
            }
        }

        // MPO-safe extended styles: WS_EX_NOREDIRECTIONBITMAP removes GDI redirection surface.
        // Never call SetLayeredWindowAttributes or UpdateLayeredWindow.
        DWORD exStyle = WS_EX_TOPMOST | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW |
                        WS_EX_NOREDIRECTIONBITMAP;
        if (!m_config.noLayered) {
            exStyle |= WS_EX_LAYERED;
        }

        const LayoutPlan initialPlan = BuildLayoutPlan();
        int x = 0, y = 0;
        UINT w = 1, h = 1;
        ComputeTargetWindowRect(initialPlan.baseHeight, x, y, w, h);
        m_posX = x;
        m_posY = y;
        m_widthPx = w;
        m_heightPx = h;

        m_hwnd = CreateWindowExW(
            exStyle,
            kWindowClassName,
            L"Back Porch Overlay",
            WS_POPUP,
            x,
            y,
            static_cast<int>(w),
            static_cast<int>(h),
            nullptr,
            nullptr,
            m_hInstance,
            this);

        if (!m_hwnd) {
            std::fwprintf(stderr, L"Error: CreateWindowExW failed (0x%08lX).\n", GetLastError());
            return false;
        }

        g_overlayHwnd.store(m_hwnd, std::memory_order_release);

        const UINT winDpi = GetDpiForWindow(m_hwnd);
        if (winDpi > 0 && winDpi != m_dpi) {
            m_dpi = winDpi;
            ComputeTargetWindowRect(initialPlan.baseHeight, x, y, w, h);
            m_posX = x;
            m_posY = y;
            m_widthPx = w;
            m_heightPx = h;
            SetWindowPos(m_hwnd, HWND_TOPMOST, x, y, static_cast<int>(w), static_cast<int>(h),
                         SWP_NOACTIVATE | SWP_NOREDRAW | SWP_NOSENDCHANGING);
        }

        return true;
    }

    bool CreateDeviceIndependentResources() {
        D2D1_FACTORY_OPTIONS options{};
        HRESULT hr = D2D1CreateFactory(
            D2D1_FACTORY_TYPE_SINGLE_THREADED,
            __uuidof(ID2D1Factory1),
            &options,
            reinterpret_cast<void**>(m_d2dFactory.ReleaseAndGetAddressOf()));
        if (FAILED(hr)) {
            std::fwprintf(stderr, L"Error: D2D1CreateFactory failed (0x%08lX).\n", static_cast<unsigned long>(hr));
            return false;
        }

        hr = DWriteCreateFactory(
            DWRITE_FACTORY_TYPE_SHARED,
            __uuidof(IDWriteFactory),
            reinterpret_cast<IUnknown**>(m_dwriteFactory.ReleaseAndGetAddressOf()));
        if (FAILED(hr)) {
            std::fwprintf(stderr, L"Error: DWriteCreateFactory failed (0x%08lX).\n", static_cast<unsigned long>(hr));
            return false;
        }

        auto makeFormat = [&](const wchar_t* family, DWRITE_FONT_WEIGHT weight, float sizeDip,
                              DWRITE_TEXT_ALIGNMENT align, ComPtr<IDWriteTextFormat>& outFmt) -> bool {
            HRESULT fmtHr = m_dwriteFactory->CreateTextFormat(
                family,
                nullptr,
                weight,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                sizeDip,
                L"en-us",
                outFmt.ReleaseAndGetAddressOf());
            if (FAILED(fmtHr)) return false;
            outFmt->SetTextAlignment(align);
            outFmt->SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
            outFmt->SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
            return true;
        };

        if (!makeFormat(L"Segoe UI", DWRITE_FONT_WEIGHT_SEMI_BOLD, 13.5f, DWRITE_TEXT_ALIGNMENT_LEADING, m_fmtTitle) ||
            !makeFormat(L"Segoe UI", DWRITE_FONT_WEIGHT_BOLD, 10.0f, DWRITE_TEXT_ALIGNMENT_CENTER, m_fmtStatePill) ||
            !makeFormat(L"Segoe UI", DWRITE_FONT_WEIGHT_SEMI_BOLD, 10.2f, DWRITE_TEXT_ALIGNMENT_CENTER, m_fmtDetailPill) ||
            !makeFormat(L"Segoe UI", DWRITE_FONT_WEIGHT_NORMAL, 10.0f, DWRITE_TEXT_ALIGNMENT_LEADING, m_fmtSource) ||
            !makeFormat(L"Segoe UI", DWRITE_FONT_WEIGHT_SEMI_BOLD, 10.0f, DWRITE_TEXT_ALIGNMENT_LEADING, m_fmtSourceState) ||
            !makeFormat(L"Consolas", DWRITE_FONT_WEIGHT_SEMI_BOLD, 10.6f, DWRITE_TEXT_ALIGNMENT_LEADING, m_fmtProgLabel) ||
            !makeFormat(L"Consolas", DWRITE_FONT_WEIGHT_NORMAL, 9.8f, DWRITE_TEXT_ALIGNMENT_TRAILING, m_fmtProgSub) ||
            !makeFormat(L"Segoe UI", DWRITE_FONT_WEIGHT_BOLD, 9.5f, DWRITE_TEXT_ALIGNMENT_CENTER, m_fmtWarnIcon) ||
            !makeFormat(L"Segoe UI", DWRITE_FONT_WEIGHT_SEMI_BOLD, 10.0f, DWRITE_TEXT_ALIGNMENT_LEADING, m_fmtWarnText) ||
            !makeFormat(L"Segoe UI", DWRITE_FONT_WEIGHT_SEMI_BOLD, 8.6f, DWRITE_TEXT_ALIGNMENT_LEADING, m_fmtStatLabel) ||
            !makeFormat(L"Consolas", DWRITE_FONT_WEIGHT_SEMI_BOLD, 11.4f, DWRITE_TEXT_ALIGNMENT_LEADING, m_fmtStatValue)) {
            std::fwprintf(stderr, L"Error: failed to create DirectWrite text formats.\n");
            return false;
        }

        // Ellipsis trimming for title, warning text, and stat values
        DWRITE_TRIMMING trimming{DWRITE_TRIMMING_GRANULARITY_CHARACTER, 0, 0};
        ComPtr<IDWriteInlineObject> titleEllipsis;
        if (SUCCEEDED(m_dwriteFactory->CreateEllipsisTrimmingSign(m_fmtTitle.Get(), titleEllipsis.GetAddressOf()))) {
            m_fmtTitle->SetTrimming(&trimming, titleEllipsis.Get());
        }
        ComPtr<IDWriteInlineObject> warnEllipsis;
        if (SUCCEEDED(m_dwriteFactory->CreateEllipsisTrimmingSign(m_fmtWarnText.Get(), warnEllipsis.GetAddressOf()))) {
            m_fmtWarnText->SetTrimming(&trimming, warnEllipsis.Get());
        }
        ComPtr<IDWriteInlineObject> statEllipsis;
        if (SUCCEEDED(m_dwriteFactory->CreateEllipsisTrimmingSign(m_fmtStatValue.Get(), statEllipsis.GetAddressOf()))) {
            m_fmtStatValue->SetTrimming(&trimming, statEllipsis.Get());
        }

        return true;
    }

    bool CreateDeviceResources() {
        ReleaseDeviceResources();

        const UINT creationFlags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
        const D3D_FEATURE_LEVEL featureLevels[] = {
            D3D_FEATURE_LEVEL_11_1,
            D3D_FEATURE_LEVEL_11_0,
            D3D_FEATURE_LEVEL_10_1,
            D3D_FEATURE_LEVEL_10_0,
        };

        HRESULT hr = D3D11CreateDevice(
            nullptr,
            D3D_DRIVER_TYPE_HARDWARE,
            nullptr,
            creationFlags,
            featureLevels,
            static_cast<UINT>(std::size(featureLevels)),
            D3D11_SDK_VERSION,
            m_d3dDevice.ReleaseAndGetAddressOf(),
            nullptr,
            m_d3dContext.ReleaseAndGetAddressOf());

        if (FAILED(hr)) {
            hr = D3D11CreateDevice(
                nullptr,
                D3D_DRIVER_TYPE_WARP,
                nullptr,
                creationFlags,
                featureLevels,
                static_cast<UINT>(std::size(featureLevels)),
                D3D11_SDK_VERSION,
                m_d3dDevice.ReleaseAndGetAddressOf(),
                nullptr,
                m_d3dContext.ReleaseAndGetAddressOf());
            if (FAILED(hr)) {
                std::fwprintf(stderr, L"Error: D3D11CreateDevice failed (0x%08lX).\n", static_cast<unsigned long>(hr));
                return false;
            }
            std::fwprintf(stderr, L"Info: using D3D11 WARP software device.\n");
        }

        ComPtr<IDXGIDevice> dxgiDevice;
        hr = m_d3dDevice.As(&dxgiDevice);
        if (FAILED(hr)) return false;

        ComPtr<IDXGIAdapter> dxgiAdapter;
        hr = dxgiDevice->GetAdapter(dxgiAdapter.GetAddressOf());
        if (FAILED(hr)) return false;

        ComPtr<IDXGIFactory2> dxgiFactory;
        hr = dxgiAdapter->GetParent(IID_PPV_ARGS(dxgiFactory.GetAddressOf()));
        if (FAILED(hr)) return false;

        DXGI_SWAP_CHAIN_DESC1 scDesc{};
        scDesc.Width = m_widthPx;
        scDesc.Height = m_heightPx;
        scDesc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        scDesc.Stereo = FALSE;
        scDesc.SampleDesc.Count = 1;
        scDesc.SampleDesc.Quality = 0;
        scDesc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        scDesc.BufferCount = 2;
        scDesc.Scaling = DXGI_SCALING_STRETCH;
        scDesc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        scDesc.AlphaMode = DXGI_ALPHA_MODE_PREMULTIPLIED;
        scDesc.Flags = 0;

        hr = dxgiFactory->CreateSwapChainForComposition(
            dxgiDevice.Get(),
            &scDesc,
            nullptr,
            m_swapChain.ReleaseAndGetAddressOf());
        if (FAILED(hr)) {
            std::fwprintf(stderr, L"Error: CreateSwapChainForComposition failed (0x%08lX).\n",
                          static_cast<unsigned long>(hr));
            return false;
        }

        hr = DCompositionCreateDevice(
            dxgiDevice.Get(),
            __uuidof(IDCompositionDevice),
            reinterpret_cast<void**>(m_dcompDevice.ReleaseAndGetAddressOf()));
        if (FAILED(hr)) return false;

        hr = m_dcompDevice->CreateTargetForHwnd(m_hwnd, TRUE, m_dcompTarget.ReleaseAndGetAddressOf());
        if (FAILED(hr)) return false;

        hr = m_dcompDevice->CreateVisual(m_dcompVisual.ReleaseAndGetAddressOf());
        if (FAILED(hr)) return false;

        hr = m_dcompVisual->SetContent(m_swapChain.Get());
        if (FAILED(hr)) return false;

        hr = m_dcompTarget->SetRoot(m_dcompVisual.Get());
        if (FAILED(hr)) return false;

        hr = m_d2dFactory->CreateDevice(dxgiDevice.Get(), m_d2dDevice.ReleaseAndGetAddressOf());
        if (FAILED(hr)) return false;

        hr = m_d2dDevice->CreateDeviceContext(D2D1_DEVICE_CONTEXT_OPTIONS_NONE, m_d2dContext.ReleaseAndGetAddressOf());
        if (FAILED(hr)) return false;

        m_d2dContext->SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
        m_d2dContext->SetUnitMode(D2D1_UNIT_MODE_DIPS);

        if (!BindSwapChainBackBuffer()) {
            return false;
        }

        hr = m_d2dContext->CreateSolidColorBrush(Palette::TextPrimary(), m_brush.ReleaseAndGetAddressOf());
        if (FAILED(hr)) return false;

        hr = m_dcompDevice->Commit();
        if (FAILED(hr)) return false;

        m_deviceReady = true;
        return true;
    }

    bool BindSwapChainBackBuffer() {
        if (!m_swapChain || !m_d2dContext) return false;

        m_d2dContext->SetTarget(nullptr);
        m_d2dTargetBitmap.Reset();

        ComPtr<IDXGISurface> backBuffer;
        HRESULT hr = m_swapChain->GetBuffer(0, IID_PPV_ARGS(backBuffer.GetAddressOf()));
        if (FAILED(hr)) return false;

        const float effDpi = static_cast<float>(m_dpi) * m_scale;
        D2D1_BITMAP_PROPERTIES1 bp = D2D1::BitmapProperties1(
            D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
            D2D1::PixelFormat(DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_PREMULTIPLIED),
            effDpi,
            effDpi);

        hr = m_d2dContext->CreateBitmapFromDxgiSurface(
            backBuffer.Get(),
            &bp,
            m_d2dTargetBitmap.ReleaseAndGetAddressOf());
        if (FAILED(hr)) return false;

        m_d2dContext->SetDpi(effDpi, effDpi);
        m_d2dContext->SetTarget(m_d2dTargetBitmap.Get());
        m_boundEffDpi = effDpi;
        return true;
    }

    void ReleaseDeviceResources() {
        m_deviceReady = false;
        if (m_d2dContext) {
            m_d2dContext->SetTarget(nullptr);
        }
        m_brush.Reset();
        m_d2dTargetBitmap.Reset();
        m_d2dContext.Reset();
        m_d2dDevice.Reset();
        m_dcompVisual.Reset();
        m_dcompTarget.Reset();
        m_dcompDevice.Reset();
        m_swapChain.Reset();
        m_d3dContext.Reset();
        m_d3dDevice.Reset();
    }

    bool EnsureGeometryMatches(const LayoutPlan& plan) {
        int targetX = 0, targetY = 0;
        UINT targetW = 1, targetH = 1;
        ComputeTargetWindowRect(plan.baseHeight, targetX, targetY, targetW, targetH);

        const bool sizeChanged = (targetW != m_widthPx || targetH != m_heightPx);
        const bool posChanged = (targetX != m_posX || targetY != m_posY);
        const float effDpi = static_cast<float>(m_dpi) * m_scale;

        if (!sizeChanged && !posChanged) {
            if (m_d2dContext && std::fabs(effDpi - m_boundEffDpi) > 0.05f) {
                return BindSwapChainBackBuffer();
            }
            return true;
        }

        m_posX = targetX;
        m_posY = targetY;

        if (!sizeChanged) {
            SetWindowPos(m_hwnd, HWND_TOPMOST, targetX, targetY, 0, 0,
                         SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOREDRAW);
            if (m_d2dContext && std::fabs(effDpi - m_boundEffDpi) > 0.05f) {
                return BindSwapChainBackBuffer();
            }
            return true;
        }

        // Dimensions changed -> resize Win32 window and DXGI swapchain cleanly
        m_widthPx = targetW;
        m_heightPx = targetH;
        SetWindowPos(m_hwnd, HWND_TOPMOST, targetX, targetY,
                     static_cast<int>(targetW), static_cast<int>(targetH),
                     SWP_NOACTIVATE | SWP_NOREDRAW);

        if (!m_deviceReady || !m_swapChain) {
            return CreateDeviceResources();
        }

        m_d2dContext->SetTarget(nullptr);
        m_d2dTargetBitmap.Reset();

        HRESULT hr = m_swapChain->ResizeBuffers(
            2,
            m_widthPx,
            m_heightPx,
            DXGI_FORMAT_B8G8R8A8_UNORM,
            0);

        if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) {
            HandleDeviceLost(hr);
            return false;
        }
        if (FAILED(hr)) {
            return false;
        }

        const bool ok = BindSwapChainBackBuffer();
        if (ok) m_boundEffDpi = effDpi;
        return ok;
    }

    void HandleDeviceLost(HRESULT hr) {
        std::fwprintf(stderr, L"Warning: D3D11/DXGI device lost (0x%08lX); attempting recovery.\n",
                      static_cast<unsigned long>(hr));
        ReleaseDeviceResources();
        if (CreateDeviceResources()) {
            KillTimer(m_hwnd, kTimerDeviceRetryId);
            UpdateGeometryAndRender(/*forceRender=*/true);
        } else if (m_hwnd) {
            SetTimer(m_hwnd, kTimerDeviceRetryId, 500, nullptr);
        }
    }

    float MeasureTextWidth(const std::wstring& text, IDWriteTextFormat* fmt) const {
        if (text.empty() || !m_dwriteFactory || !fmt) return 0.0f;
        ComPtr<IDWriteTextLayout> layout;
        if (FAILED(m_dwriteFactory->CreateTextLayout(
                text.c_str(),
                static_cast<UINT32>(text.size()),
                fmt,
                kBaseCardWidthDip * 2.0f,
                40.0f,
                layout.GetAddressOf()))) {
            return 0.0f;
        }
        DWRITE_TEXT_METRICS metrics{};
        if (FAILED(layout->GetMetrics(&metrics))) return 0.0f;
        return metrics.widthIncludingTrailingWhitespace;
    }

    LayoutPlan BuildLayoutPlan() const {
        LayoutPlan plan{};
        constexpr float kInnerW = kBaseCardWidthDip - 2.0f * kCardPadXDip;
        float curY = kCardPadTopDip;

        // 1. Header row (24 DIPs)
        plan.headerY = curY;
        curY += 24.0f;

        // 2. Wrapped case pills (up to 3 rows)
        if (!m_payload.pills.empty()) {
            plan.hasPills = true;
            curY += 7.0f;
            constexpr float kPillH = 20.0f;
            constexpr float kPillPadX = 6.0f;
            constexpr float kGapX = 5.0f;
            constexpr float kGapY = 5.0f;

            float x = kCardPadXDip;
            float y = curY;
            int row = 0;

            for (size_t i = 0; i < m_payload.pills.size(); ++i) {
                const auto& pill = m_payload.pills[i];
                const float textW = std::ceil(MeasureTextWidth(pill.text, m_fmtDetailPill.Get()));
                const float pillW = std::min(kInnerW, textW + 2.0f * kPillPadX);

                if (x > kCardPadXDip && (x + pillW) > (kCardPadXDip + kInnerW + 0.5f)) {
                    ++row;
                    if (row >= kMaxPillRows) {
                        // Overflow summary badge on the last row if space allows
                        const size_t rem = m_payload.pills.size() - i;
                        wchar_t moreBuf[24]{};
                        std::swprintf(moreBuf, std::size(moreBuf), L"+%zu", rem);
                        PillSpec moreSpec{};
                        moreSpec.text = moreBuf;
                        const float moreW = std::ceil(MeasureTextWidth(moreSpec.text, m_fmtDetailPill.Get())) + 2.0f * kPillPadX;
                        if (x + moreW <= kCardPadXDip + kInnerW + 0.5f) {
                            plan.pills.push_back({x, y, moreW, std::move(moreSpec)});
                        }
                        break;
                    }
                    x = kCardPadXDip;
                    y += kPillH + kGapY;
                }

                plan.pills.push_back({x, y, pillW, pill});
                x += pillW + kGapX;
            }
            curY = y + kPillH;
        }

        // 3. Capture readiness sources row(s)
        if (!m_payload.sources.empty()) {
            plan.hasSources = true;
            if (plan.hasPills) {
                curY += 8.0f;
                plan.sourcesDividerY = curY;
                curY += 6.0f;
            } else {
                curY += 7.0f;
            }

            constexpr float kSrcRowH = 16.0f;
            constexpr float kSrcGapX = 12.0f;
            constexpr float kSrcGapY = 4.0f;

            float x = kCardPadXDip;
            float y = curY;
            for (const auto& src : m_payload.sources) {
                const std::wstring prefix = src.label.empty() ? L"" : (src.label + L": ");
                const float wPrefix = MeasureTextWidth(prefix, m_fmtSource.Get());
                const float wState = MeasureTextWidth(src.state, m_fmtSourceState.Get());
                const float itemW = std::ceil(wPrefix + wState);

                if (x > kCardPadXDip && (x + itemW) > (kCardPadXDip + kInnerW + 0.5f)) {
                    x = kCardPadXDip;
                    y += kSrcRowH + kSrcGapY;
                }
                plan.sources.push_back({x, y, itemW, src});
                x += itemW + kSrcGapX;
            }
            curY = y + kSrcRowH;
        }

        // 4. Progress bar section
        const bool showProgress = (m_payload.progress.mode != L"none") &&
                                  (!m_payload.progress.label.empty() || m_payload.progress.total > 0);
        if (showProgress) {
            plan.hasProgress = true;
            curY += 8.0f;
            plan.progressDividerY = curY;
            curY += 7.0f;
            plan.progressLabelY = curY;
            curY += 16.0f + 5.0f;
            plan.progressBarY = curY;
            curY += 10.0f;
        }

        // 5. Optional compact amber MPO fallback warning banner (above stats footer)
        if (m_payload.warning.has_value() && !m_payload.warning->text.empty()) {
            plan.hasWarning = true;
            curY += 8.0f;
            plan.warningY = curY;
            curY += 24.0f;
        }

        // 6. Stats footer grid
        if (!m_payload.stats.empty()) {
            plan.hasStats = true;
            curY += 8.0f;
            plan.statsDividerY = curY;
            curY += 7.0f;
            plan.statsY = curY;
            curY += 32.0f;
        }

        plan.baseHeight = curY + kCardPadBottomDip;
        return plan;
    }

    void DrawPill(float x, float y, float w, float h, const std::wstring& label,
                  D2D1_COLOR_F bgColor, D2D1_COLOR_F borderColor, D2D1_COLOR_F textColor,
                  bool hasDot, D2D1_COLOR_F dotColor, IDWriteTextFormat* fmt, float padX = 6.0f) {
        const D2D1_ROUNDED_RECT pillRect = D2D1::RoundedRect(
            D2D1::RectF(x + 0.5f, y + 0.5f, x + w - 0.5f, y + h - 0.5f),
            3.0f,
            3.0f);

        m_brush->SetColor(bgColor);
        m_d2dContext->FillRoundedRectangle(pillRect, m_brush.Get());

        m_brush->SetColor(borderColor);
        m_d2dContext->DrawRoundedRectangle(pillRect, m_brush.Get(), 1.0f);

        float dotReserve = 0.0f;
        if (hasDot) {
            dotReserve = 9.0f;
            const float dotCx = x + padX + 2.6f;
            const float dotCy = y + h * 0.5f;
            m_brush->SetColor(dotColor);
            m_d2dContext->FillEllipse(D2D1::Ellipse(D2D1::Point2F(dotCx, dotCy), 2.5f, 2.5f), m_brush.Get());
        }

        const D2D1_RECT_F textRect = D2D1::RectF(
            x + padX + dotReserve - 0.5f,
            y,
            x + w - padX + 0.5f,
            y + h);

        m_brush->SetColor(textColor);
        m_d2dContext->DrawTextW(
            label.c_str(),
            static_cast<UINT32>(label.size()),
            fmt,
            textRect,
            m_brush.Get(),
            D2D1_DRAW_TEXT_OPTIONS_CLIP);
    }

    void UpdateGeometryAndRender(bool forceRender) {
        if (!m_deviceReady || !m_d2dContext || !m_swapChain || !m_dcompDevice) {
            return;
        }
        if (m_cloaked && !forceRender) {
            m_dirty = true;
            return;
        }

        const LayoutPlan plan = BuildLayoutPlan();
        if (!EnsureGeometryMatches(plan)) {
            return;
        }

        m_dirty = false;
        m_d2dContext->BeginDraw();

        // Transparent clear outside rounded card
        m_d2dContext->Clear(D2D1::ColorF(0.0f, 0.0f, 0.0f, 0.0f));

        const D2D1_ROUNDED_RECT cardRect = D2D1::RoundedRect(
            D2D1::RectF(0.5f, 0.5f, plan.baseWidth - 0.5f, plan.baseHeight - 0.5f),
            kCardRadiusDip,
            kCardRadiusDip);

        m_brush->SetColor(Palette::CardBg());
        m_d2dContext->FillRoundedRectangle(cardRect, m_brush.Get());

        m_brush->SetColor(Palette::CardBorder());
        m_d2dContext->DrawRoundedRectangle(cardRect, m_brush.Get(), 1.0f);

        constexpr float kInnerRight = kBaseCardWidthDip - kCardPadXDip;
        constexpr float kInnerW = kBaseCardWidthDip - 2.0f * kCardPadXDip;

        // --- 1. Header row ---
        float titleRight = kInnerRight;
        if (!m_payload.status.empty()) {
            const float stTextW = std::ceil(MeasureTextWidth(m_payload.status, m_fmtStatePill.Get()));
            const float stPillW = 7.5f + stTextW + 7.5f;
            const float stPillX = kInnerRight - stPillW;
            DrawPill(
                stPillX,
                plan.headerY + 1.5f,
                stPillW,
                21.0f,
                m_payload.status,
                m_payload.statusBg,
                m_payload.statusBorder,
                m_payload.statusFg,
                false,
                m_payload.statusDot,
                m_fmtStatePill.Get(),
                7.5f);
            titleRight = stPillX - 8.0f;
        }

        const D2D1_RECT_F titleRect = D2D1::RectF(kCardPadXDip, plan.headerY, std::max(kCardPadXDip, titleRight), plan.headerY + 24.0f);
        m_brush->SetColor(Palette::TextPrimary());
        m_d2dContext->DrawTextW(
            m_payload.title.c_str(),
            static_cast<UINT32>(m_payload.title.size()),
            m_fmtTitle.Get(),
            titleRect,
            m_brush.Get(),
            D2D1_DRAW_TEXT_OPTIONS_CLIP);

        // --- 2. Wrapped Case Pills ---
        for (const auto& item : plan.pills) {
            DrawPill(
                item.x,
                item.y,
                item.w,
                20.0f,
                item.spec.text,
                item.spec.bg,
                item.spec.border,
                item.spec.fg,
                false,
                item.spec.fg,
                m_fmtDetailPill.Get(),
                6.0f);
        }

        // --- 3. Capture Readiness Sources ---
        if (plan.hasSources) {
            if (plan.sourcesDividerY > 0.0f) {
                m_brush->SetColor(Palette::Divider());
                m_d2dContext->DrawLine(
                    D2D1::Point2F(kCardPadXDip, plan.sourcesDividerY + 0.5f),
                    D2D1::Point2F(kInnerRight, plan.sourcesDividerY + 0.5f),
                    m_brush.Get(),
                    1.0f);
            }

            for (const auto& item : plan.sources) {
                float tx = item.x;
                if (!item.spec.label.empty()) {
                    const std::wstring prefix = item.spec.label + L": ";
                    const float pw = std::ceil(MeasureTextWidth(prefix, m_fmtSource.Get()));
                    m_brush->SetColor(Palette::TextMuted());
                    m_d2dContext->DrawTextW(
                        prefix.c_str(),
                        static_cast<UINT32>(prefix.size()),
                        m_fmtSource.Get(),
                        D2D1::RectF(tx, item.y, tx + pw + 2.0f, item.y + 16.0f),
                        m_brush.Get());
                    tx += pw;
                }
                if (!item.spec.state.empty()) {
                    m_brush->SetColor(item.spec.color);
                    m_d2dContext->DrawTextW(
                        item.spec.state.c_str(),
                        static_cast<UINT32>(item.spec.state.size()),
                        m_fmtSourceState.Get(),
                        D2D1::RectF(tx, item.y, item.x + item.w + 4.0f, item.y + 16.0f),
                        m_brush.Get());
                }
            }
        }

        // --- 4. Progress Bar Section ---
        if (plan.hasProgress) {
            m_brush->SetColor(Palette::Divider());
            m_d2dContext->DrawLine(
                D2D1::Point2F(kCardPadXDip, plan.progressDividerY + 0.5f),
                D2D1::Point2F(kInnerRight, plan.progressDividerY + 0.5f),
                m_brush.Get(),
                1.0f);

            const float subW = m_payload.progress.sublabel.empty()
                ? 0.0f
                : std::min(kInnerW * 0.62f, std::ceil(MeasureTextWidth(m_payload.progress.sublabel, m_fmtProgSub.Get())) + 4.0f);

            if (!m_payload.progress.label.empty()) {
                m_brush->SetColor(Palette::TextPrimary());
                m_d2dContext->DrawTextW(
                    m_payload.progress.label.c_str(),
                    static_cast<UINT32>(m_payload.progress.label.size()),
                    m_fmtProgLabel.Get(),
                    D2D1::RectF(kCardPadXDip, plan.progressLabelY, kInnerRight - subW - (subW > 0.0f ? 6.0f : 0.0f), plan.progressLabelY + 16.0f),
                    m_brush.Get(),
                    D2D1_DRAW_TEXT_OPTIONS_CLIP);
            }

            if (!m_payload.progress.sublabel.empty()) {
                m_brush->SetColor(Palette::TextMuted());
                m_d2dContext->DrawTextW(
                    m_payload.progress.sublabel.c_str(),
                    static_cast<UINT32>(m_payload.progress.sublabel.size()),
                    m_fmtProgSub.Get(),
                    D2D1::RectF(kInnerRight - subW, plan.progressLabelY, kInnerRight, plan.progressLabelY + 16.0f),
                    m_brush.Get(),
                    D2D1_DRAW_TEXT_OPTIONS_CLIP);
            }

            const D2D1_ROUNDED_RECT trackRect = D2D1::RoundedRect(
                D2D1::RectF(kCardPadXDip + 0.5f, plan.progressBarY + 0.5f, kInnerRight - 0.5f, plan.progressBarY + 9.5f),
                3.0f,
                3.0f);
            m_brush->SetColor(Palette::BarTrackBg());
            m_d2dContext->FillRoundedRectangle(trackRect, m_brush.Get());

            const float frac = std::clamp(m_payload.progress.fraction, 0.0f, 1.0f);
            if (frac > 0.0f) {
                const float fillW = std::max(4.0f, (kInnerW - 2.0f) * frac);
                const D2D1_ROUNDED_RECT fillRect = D2D1::RoundedRect(
                    D2D1::RectF(kCardPadXDip + 1.0f, plan.progressBarY + 1.0f,
                                kCardPadXDip + 1.0f + fillW, plan.progressBarY + 9.0f),
                    2.5f,
                    2.5f);
                m_brush->SetColor(m_payload.progress.color);
                m_d2dContext->FillRoundedRectangle(fillRect, m_brush.Get());
            }

            m_brush->SetColor(Palette::BarTrackBorder());
            m_d2dContext->DrawRoundedRectangle(trackRect, m_brush.Get(), 1.0f);
        }

        // --- 5. Optional Compact Amber MPO Fallback Warning Banner ---
        if (plan.hasWarning && m_payload.warning.has_value()) {
            const auto& warn = *m_payload.warning;
            constexpr float kWarnH = 24.0f;
            const D2D1_ROUNDED_RECT warnRect = D2D1::RoundedRect(
                D2D1::RectF(kCardPadXDip + 0.5f, plan.warningY + 0.5f,
                            kInnerRight - 0.5f, plan.warningY + kWarnH - 0.5f),
                4.0f,
                4.0f);

            m_brush->SetColor(warn.bg);
            m_d2dContext->FillRoundedRectangle(warnRect, m_brush.Get());

            m_brush->SetColor(warn.border);
            m_d2dContext->DrawRoundedRectangle(warnRect, m_brush.Get(), 1.0f);

            // Crisp vector '!' badge on the left (scales cleanly with DPI & scale, no emoji dependency)
            const float badgeCx = kCardPadXDip + 13.0f;
            const float badgeCy = plan.warningY + kWarnH * 0.5f;
            m_brush->SetColor(warn.fg);
            m_d2dContext->FillEllipse(D2D1::Ellipse(D2D1::Point2F(badgeCx, badgeCy), 6.2f, 6.2f), m_brush.Get());

            m_brush->SetColor(Palette::FromHex(0x1A1A1C, 1.0f));
            m_d2dContext->DrawTextW(
                L"!",
                1,
                m_fmtWarnIcon.Get(),
                D2D1::RectF(badgeCx - 6.0f, plan.warningY, badgeCx + 6.0f, plan.warningY + kWarnH),
                m_brush.Get());

            m_brush->SetColor(warn.fg);
            m_d2dContext->DrawTextW(
                warn.text.c_str(),
                static_cast<UINT32>(warn.text.size()),
                m_fmtWarnText.Get(),
                D2D1::RectF(kCardPadXDip + 24.0f, plan.warningY, kInnerRight - 7.0f, plan.warningY + kWarnH),
                m_brush.Get(),
                D2D1_DRAW_TEXT_OPTIONS_CLIP);
        }

        // --- 6. Stats Footer Grid (2-4 columns) ---
        if (plan.hasStats) {
            m_brush->SetColor(Palette::Divider());
            m_d2dContext->DrawLine(
                D2D1::Point2F(kCardPadXDip, plan.statsDividerY + 0.5f),
                D2D1::Point2F(kInnerRight, plan.statsDividerY + 0.5f),
                m_brush.Get(),
                1.0f);

            const size_t nCols = m_payload.stats.size();
            const float colW = kInnerW / static_cast<float>(std::max<size_t>(1, nCols));

            for (size_t i = 0; i < nCols; ++i) {
                const auto& st = m_payload.stats[i];
                const float cx = kCardPadXDip + colW * static_cast<float>(i);
                const float cr = cx + colW - 6.0f;

                if (i > 0) {
                    m_brush->SetColor(Palette::Divider());
                    m_d2dContext->DrawLine(
                        D2D1::Point2F(cx - 4.0f, plan.statsY + 3.0f),
                        D2D1::Point2F(cx - 4.0f, plan.statsY + 28.0f),
                        m_brush.Get(),
                        1.0f);
                }

                m_brush->SetColor(Palette::TextSubtle());
                m_d2dContext->DrawTextW(
                    st.label.c_str(),
                    static_cast<UINT32>(st.label.size()),
                    m_fmtStatLabel.Get(),
                    D2D1::RectF(cx, plan.statsY, cr, plan.statsY + 12.0f),
                    m_brush.Get(),
                    D2D1_DRAW_TEXT_OPTIONS_CLIP);

                m_brush->SetColor(st.color);
                m_d2dContext->DrawTextW(
                    st.value.c_str(),
                    static_cast<UINT32>(st.value.size()),
                    m_fmtStatValue.Get(),
                    D2D1::RectF(cx, plan.statsY + 13.0f, cr, plan.statsY + 31.0f),
                    m_brush.Get(),
                    D2D1_DRAW_TEXT_OPTIONS_CLIP);
            }
        }

        HRESULT hr = m_d2dContext->EndDraw();
        if (hr == D2DERR_RECREATE_TARGET) {
            HandleDeviceLost(hr);
            return;
        }
        if (FAILED(hr)) return;

        hr = m_swapChain->Present(0, 0);
        if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) {
            HandleDeviceLost(hr);
            return;
        }
        if (SUCCEEDED(hr)) {
            m_dcompDevice->Commit();
        }
    }

    void SetCloaked(bool cloak, bool renderIfDirty = true) {
        if (!m_hwnd) return;
        const bool wasCloaked = m_cloaked;
        m_cloaked = cloak;
        if (m_cloaked) {
            KillTimer(m_hwnd, kTimerZOrderReassertId);
        }
        if (!m_cloaked && renderIfDirty && m_dirty) {
            UpdateGeometryAndRender(/*forceRender=*/true);
        }
        if (wasCloaked != cloak || !renderIfDirty) {
            const BOOL val = cloak ? TRUE : FALSE;
            DwmSetWindowAttribute(m_hwnd, DWMWA_CLOAK, &val, sizeof(val));
        }
    }

    void ProcessPendingIpc() {
        PendingIpcUpdate batch{};
        {
            std::lock_guard<std::mutex> lock(m_ipcMutex);
            batch = std::move(m_pending);
            m_pending = PendingIpcUpdate{};
        }

        bool needRender = false;
        bool targetCloak = m_cloaked;
        bool cloakSpecified = false;

        if (batch.hasConfig) {
            if (batch.monitorIndex.has_value() && *batch.monitorIndex != m_monitorIndex) {
                SelectMonitor(*batch.monitorIndex);
                needRender = true;
            }
            if (batch.corner.has_value() && *batch.corner != m_corner) {
                m_corner = *batch.corner;
                needRender = true;
            }
            if (batch.scale.has_value() && std::fabs(*batch.scale - m_scale) > 0.001f) {
                m_scale = std::clamp(*batch.scale, kMinScale, kMaxScale);
                needRender = true;
            }
            if (batch.visible.has_value()) {
                targetCloak = !(*batch.visible);
                cloakSpecified = true;
            }
        }

        if (batch.hasState) {
            m_payload = std::move(batch.state);
            needRender = true;
        }

        if (needRender) {
            m_dirty = true;
        }

        if (cloakSpecified) {
            if (!targetCloak) {
                if (m_dirty) {
                    UpdateGeometryAndRender(/*forceRender=*/true);
                }
                SetCloaked(false, /*renderIfDirty=*/false);
            } else {
                SetCloaked(true, /*renderIfDirty=*/false);
            }
        } else if (needRender && !m_cloaked) {
            UpdateGeometryAndRender(/*forceRender=*/false);
        }
    }

    void OnDemoTick() {
        m_demoShots = (m_demoShots % 50) + 1;
        const double phase = static_cast<double>(m_demoShots) * 0.35;
        m_payload = MakeDemoPayload(
            m_demoShots,
            true,
            10.75 + 0.14 * std::sin(phase),
            17.82 + 0.38 * std::cos(phase * 0.7),
            24.1 + 0.4 * std::sin(phase * 0.5),
            m_config.demoWarning);
        m_dirty = true;
        if (!m_cloaked) {
            UpdateGeometryAndRender(/*forceRender=*/false);
        }
    }

    void ConfigureTimers() {
        if (!m_hwnd) return;
        if (m_config.demoMode && m_config.tickHz > 0.0) {
            const UINT intervalMs = std::max<UINT>(16u, static_cast<UINT>(std::lround(1000.0 / m_config.tickHz)));
            SetTimer(m_hwnd, kTimerTickId, intervalMs, nullptr);
        }
        if (m_config.cloakToggleSec > 0.0) {
            const UINT intervalMs = std::max<UINT>(100u, static_cast<UINT>(std::lround(m_config.cloakToggleSec * 1000.0)));
            SetTimer(m_hwnd, kTimerCloakId, intervalMs, nullptr);
        }
    }

    void CleanupTimers() {
        if (!m_hwnd) return;
        KillTimer(m_hwnd, kTimerTickId);
        KillTimer(m_hwnd, kTimerCloakId);
        KillTimer(m_hwnd, kTimerDeviceRetryId);
        KillTimer(m_hwnd, kTimerZOrderReassertId);
    }

    void InstallForegroundHook() {
        if (m_foregroundHook) return;
        m_foregroundHook = SetWinEventHook(
            EVENT_SYSTEM_FOREGROUND,
            EVENT_SYSTEM_FOREGROUND,
            nullptr,
            OnForegroundChanged,
            0,
            0,
            WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS);
    }

    void UninstallForegroundHook() {
        if (m_foregroundHook) {
            UnhookWinEvent(m_foregroundHook);
            m_foregroundHook = nullptr;
        }
    }

    void ReassertTopmost() {
        if (!m_hwnd || m_cloaked) return;
        SetWindowPos(
            m_hwnd,
            HWND_TOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
    }

    void HandleForegroundChanged() {
        if (!m_hwnd || m_cloaked) return;
        ReassertTopmost();
        SetTimer(m_hwnd, kTimerZOrderReassertId, kZOrderReassertDelayMs, nullptr);
    }

    static void CALLBACK OnForegroundChanged(
        HWINEVENTHOOK,
        DWORD event,
        HWND,
        LONG,
        LONG,
        DWORD,
        DWORD) {
        if (event != EVENT_SYSTEM_FOREGROUND) return;
        HWND hwnd = g_overlayHwnd.load(std::memory_order_acquire);
        if (!hwnd) return;
        auto* self = reinterpret_cast<OverlayApp*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        if (self) {
            self->HandleForegroundChanged();
        }
    }

    static LRESULT CALLBACK StaticWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
        OverlayApp* self = nullptr;
        if (msg == WM_NCCREATE) {
            auto* cs = reinterpret_cast<CREATESTRUCTW*>(lParam);
            self = reinterpret_cast<OverlayApp*>(cs->lpCreateParams);
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
            self->m_hwnd = hwnd;
        } else {
            self = reinterpret_cast<OverlayApp*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        }

        if (self) {
            return self->HandleMessage(hwnd, msg, wParam, lParam);
        }
        return DefWindowProcW(hwnd, msg, wParam, lParam);
    }

    LRESULT HandleMessage(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
        switch (msg) {
        case WM_NCHITTEST:
            return HTTRANSPARENT;

        case WM_MOUSEACTIVATE:
            return MA_NOACTIVATE;

        case WM_ERASEBKGND:
            return 1;

        case WM_DPICHANGED: {
            const UINT newDpi = HIWORD(wParam);
            if (newDpi > 0 && newDpi != m_dpi) {
                m_dpi = newDpi;
                m_dirty = true;
                if (!m_cloaked) {
                    UpdateGeometryAndRender(/*forceRender=*/false);
                }
            }
            return 0;
        }

        case WM_TIMER:
            if (wParam == kTimerTickId) {
                OnDemoTick();
            } else if (wParam == kTimerCloakId) {
                SetCloaked(!m_cloaked);
            } else if (wParam == kTimerDeviceRetryId) {
                if (CreateDeviceResources()) {
                    KillTimer(hwnd, kTimerDeviceRetryId);
                    m_dirty = true;
                    if (!m_cloaked) {
                        UpdateGeometryAndRender(/*forceRender=*/true);
                    }
                }
            } else if (wParam == kTimerZOrderReassertId) {
                KillTimer(hwnd, kTimerZOrderReassertId);
                ReassertTopmost();
            }
            return 0;

        case WM_APP_IPC_UPDATE:
            ProcessPendingIpc();
            return 0;

        case WM_APP_QUIT:
        case WM_CLOSE:
            DestroyWindow(hwnd);
            return 0;

        case WM_DESTROY:
            UninstallForegroundHook();
            CleanupTimers();
            g_overlayHwnd.store(nullptr, std::memory_order_release);
            m_hwnd = nullptr;
            PostQuitMessage(0);
            return 0;

        default:
            return DefWindowProcW(hwnd, msg, wParam, lParam);
        }
    }

    Config m_config;
    HudPayload m_payload;
    int m_demoShots = 18;

    HINSTANCE m_hInstance = nullptr;
    HWND m_hwnd = nullptr;
    HWINEVENTHOOK m_foregroundHook = nullptr;
    int m_monitorIndex = 0;
    MonitorEntry m_monitor{};
    Corner m_corner = Corner::TopLeft;
    float m_scale = 1.0f;
    UINT m_dpi = 96;
    float m_boundEffDpi = 96.0f;
    int m_posX = 0;
    int m_posY = 0;
    UINT m_widthPx = 420;
    UINT m_heightPx = 120;
    bool m_cloaked = false;
    bool m_dirty = false;
    bool m_deviceReady = false;

    std::mutex m_ipcMutex;
    PendingIpcUpdate m_pending;

    // Device-independent D2D / DirectWrite resources
    ComPtr<ID2D1Factory1> m_d2dFactory;
    ComPtr<IDWriteFactory> m_dwriteFactory;
    ComPtr<IDWriteTextFormat> m_fmtTitle;
    ComPtr<IDWriteTextFormat> m_fmtStatePill;
    ComPtr<IDWriteTextFormat> m_fmtDetailPill;
    ComPtr<IDWriteTextFormat> m_fmtSource;
    ComPtr<IDWriteTextFormat> m_fmtSourceState;
    ComPtr<IDWriteTextFormat> m_fmtProgLabel;
    ComPtr<IDWriteTextFormat> m_fmtProgSub;
    ComPtr<IDWriteTextFormat> m_fmtWarnIcon;
    ComPtr<IDWriteTextFormat> m_fmtWarnText;
    ComPtr<IDWriteTextFormat> m_fmtStatLabel;
    ComPtr<IDWriteTextFormat> m_fmtStatValue;

    // Device-dependent D3D11 / DXGI / DirectComposition / D2D resources
    ComPtr<ID3D11Device> m_d3dDevice;
    ComPtr<ID3D11DeviceContext> m_d3dContext;
    ComPtr<IDXGISwapChain1> m_swapChain;
    ComPtr<IDCompositionDevice> m_dcompDevice;
    ComPtr<IDCompositionTarget> m_dcompTarget;
    ComPtr<IDCompositionVisual> m_dcompVisual;
    ComPtr<ID2D1Device> m_d2dDevice;
    ComPtr<ID2D1DeviceContext> m_d2dContext;
    ComPtr<ID2D1Bitmap1> m_d2dTargetBitmap;
    ComPtr<ID2D1SolidColorBrush> m_brush;
};

} // namespace

int wmain(int argc, wchar_t** argv) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    Config config;
    if (!ParseArgs(argc, argv, config)) {
        std::fwprintf(stderr, L"\nUse --help for usage.\n");
        return 2;
    }
    if (config.showHelp) {
        PrintUsage();
        return 0;
    }
    if (config.showVersion) {
        WriteStdoutUtf8(GetOverlayVersion() + "\n");
        return 0;
    }
    if (config.listMonitors) {
        PrintMonitorsJson();
        return 0;
    }

    SetConsoleCtrlHandler(ConsoleCtrlHandler, TRUE);

    OverlayApp app(config);
    if (!app.Initialize(GetModuleHandleW(nullptr))) {
        return 1;
    }

    const HWND hwnd = app.GetHwnd();
    std::atomic<bool> stdinDone{false};
    const bool exitOnEof = !config.demoMode ||
                           (GetFileType(GetStdHandle(STD_INPUT_HANDLE)) == FILE_TYPE_PIPE);

    // Background stdin IPC reader: parses newline-delimited JSON and posts coalesced updates to UI thread
    std::thread stdinThread([&app, hwnd, &stdinDone, exitOnEof]() {
        std::string line;
        while (std::getline(std::cin, line)) {
            const std::string trimmed = TrimAscii(line);
            if (trimmed.empty()) continue;

            if (trimmed[0] == '{') {
                const json parsed = json::parse(trimmed, nullptr, /*allow_exceptions=*/false);
                if (parsed.is_discarded() || !parsed.is_object()) {
                    std::fwprintf(stderr, L"Warning: ignoring malformed JSON IPC line.\n");
                    continue;
                }
                const std::string type = parsed.contains("type") && parsed["type"].is_string()
                    ? LowerAscii(parsed["type"].get<std::string>())
                    : std::string{};

                if (type == "quit") {
                    PostMessageW(hwnd, WM_APP_QUIT, 0, 0);
                    stdinDone.store(true, std::memory_order_release);
                    return;
                } else if (type == "config") {
                    std::optional<int> mon;
                    std::optional<Corner> corner;
                    std::optional<float> scale;
                    std::optional<bool> vis;

                    if (parsed.contains("monitor") && parsed["monitor"].is_number_integer()) {
                        mon = std::max(0, parsed["monitor"].get<int>());
                    }
                    if (parsed.contains("corner") && parsed["corner"].is_string()) {
                        Corner c{};
                        if (ParseCornerString(parsed["corner"].get<std::string>(), c)) {
                            corner = c;
                        }
                    }
                    if (parsed.contains("scale") && parsed["scale"].is_number()) {
                        scale = std::clamp(parsed["scale"].get<float>(), kMinScale, kMaxScale);
                    }
                    if (parsed.contains("visible") && parsed["visible"].is_boolean()) {
                        vis = parsed["visible"].get<bool>();
                    }
                    app.EnqueueConfig(mon, corner, scale, vis);
                } else if (type == "state") {
                    std::optional<bool> vis;
                    if (parsed.contains("visible") && parsed["visible"].is_boolean()) {
                        vis = parsed["visible"].get<bool>();
                    }
                    HudPayload payload = ParseStateJson(parsed);
                    app.EnqueueState(std::move(payload), vis);
                }
                continue;
            }

            // Backward-compatible plain text commands
            const std::string cmd = LowerAscii(trimmed);
            if (cmd == "show") {
                app.EnqueueConfig(std::nullopt, std::nullopt, std::nullopt, true);
            } else if (cmd == "hide") {
                app.EnqueueConfig(std::nullopt, std::nullopt, std::nullopt, false);
            } else if (cmd == "quit" || cmd == "exit") {
                PostMessageW(hwnd, WM_APP_QUIT, 0, 0);
                stdinDone.store(true, std::memory_order_release);
                return;
            }
        }

        stdinDone.store(true, std::memory_order_release);
        // Parent closed stdin or crashed -> exit cleanly so overlay can never become orphaned
        if (exitOnEof) {
            PostMessageW(hwnd, WM_CLOSE, 0, 0);
        }
    });

    const int exitCode = app.RunMessageLoop();

    if (!stdinDone.load(std::memory_order_acquire)) {
        CancelSynchronousIo(stdinThread.native_handle());
        if (stdinThread.joinable()) {
            stdinThread.detach();
        }
    } else if (stdinThread.joinable()) {
        stdinThread.join();
    }

    return exitCode;
}
