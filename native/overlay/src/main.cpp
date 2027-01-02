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

    static D2D1_COLOR_F QuickArmBg()     { return FromHex(0x06B6D4, 0.16f); }
    static D2D1_COLOR_F QuickArmBorder() { return FromHex(0x22D3EE, 0.54f); }
    static D2D1_COLOR_F QuickArmText()   { return FromHex(0x67E8F9, 1.00f); }
    static D2D1_COLOR_F DotQuickArm()    { return FromHex(0x22D3EE, 1.00f); }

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

    // Dual-line min/max frametime graph tokens (matching Back Porch Workbench Frametime chart)
    static D2D1_COLOR_F GraphBg()        { return FromHex(0x141417, 0.94f); }
    static D2D1_COLOR_F GraphBorder()    { return FromHex(0x323238, 0.95f); }
    static D2D1_COLOR_F GraphGrid()      { return FromHex(0x6E6E78, 0.42f); }
    static D2D1_COLOR_F GraphPresent()   { return FromHex(0x2E86DE, 0.92f); } // Present FT (behind)
    static D2D1_COLOR_F GraphDisplay()   { return FromHex(0xFFFFFF, 0.98f); } // Display FT (front)
    static D2D1_COLOR_F GraphAxisText()  { return FromHex(0x8E8E98, 1.00f); }
    static D2D1_COLOR_F GraphFrozenScrim(){ return FromHex(0x141417, 0.38f); }
    static D2D1_COLOR_F GraphFrozenBg()  { return FromHex(0x2D2615, 0.92f); }
    static D2D1_COLOR_F GraphFrozenBd()  { return FromHex(0xF5A623, 0.58f); }
    // Clipped spike indicators (display hitch = red-orange, present-only = warm amber)
    static D2D1_COLOR_F GraphClipDisplay()     { return FromHex(0xEF4444, 1.00f); }
    static D2D1_COLOR_F GraphClipDisplayBg()   { return FromHex(0xEF4444, 0.22f); }
    static D2D1_COLOR_F GraphClipDisplayBd()   { return FromHex(0xEF4444, 0.62f); }
    static D2D1_COLOR_F GraphClipDisplayText() { return FromHex(0xFCA5A5, 1.00f); }
    static D2D1_COLOR_F GraphClipPresent()     { return FromHex(0xF59E0B, 1.00f); }
    static D2D1_COLOR_F GraphClipPresentBg()   { return FromHex(0xF59E0B, 0.20f); }
    static D2D1_COLOR_F GraphClipPresentBd()   { return FromHex(0xF59E0B, 0.60f); }
    static D2D1_COLOR_F GraphClipPresentText() { return FromHex(0xFCD34D, 1.00f); }
    // Clipped PSO stall pip & graph badge tokens (distinct amber-gold vs red display clip)
    static D2D1_COLOR_F GraphClipPso()         { return FromHex(0xFB923C, 1.00f); }
    static D2D1_COLOR_F GraphClipPsoBg()       { return FromHex(0xF59E0B, 0.24f); }
    static D2D1_COLOR_F GraphClipPsoBd()       { return FromHex(0xFB923C, 0.85f); }
    static D2D1_COLOR_F GraphClipPsoText()     { return FromHex(0xFEF3C7, 1.00f); }
    // 3-tier PSO / info / stall banner tokens (matching ui/colors.py)
    static D2D1_COLOR_F InfoBg()         { return FromHex(0x12263B, 0.92f); }
    static D2D1_COLOR_F InfoBorder()     { return FromHex(0x60A5FA, 0.82f); }
    static D2D1_COLOR_F InfoText()       { return FromHex(0xDBEAFE, 1.00f); }
    static D2D1_COLOR_F StallBg()        { return FromHex(0x3B1814, 0.92f); }
    static D2D1_COLOR_F StallBorder()    { return FromHex(0xEF4444, 0.80f); }
    static D2D1_COLOR_F StallText()      { return FromHex(0xFCA5A5, 1.00f); }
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
    bool demoLive = false;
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
    std::wstring severity = L"warn"; // "warn" | "warmup" | "stall"
    std::wstring icon = L"!";        // "!" | "i"
    D2D1_COLOR_F bg = Palette::FromHex(0x362812, 0.92f);
    D2D1_COLOR_F border = Palette::FromHex(0xF5A623, 0.50f);
    D2D1_COLOR_F fg = Palette::ArmedText();
};

struct GraphSpec {
    bool enabled = false;
    bool frozen = false;
    float windowSec = 6.0f;
    float refMs = 0.0f;
    std::wstring refLabel;
    float yMaxMs = 0.0f;
    float yMidMs = 0.0f;
    float clippedPeakMs = 0.0f;
    std::wstring clippedPeakSource; // L"display" | L"present" | empty
    bool clippedPeakIsPso = false;
    std::vector<int> psoStallBuckets;
    std::vector<float> pMin;
    std::vector<float> pMax;
    std::vector<float> dMin;
    std::vector<float> dMax;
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
    GraphSpec graph;

    // Inline zero-height-shift live PSO telemetry
    std::wstring psoSeverity = L"none"; // "none" | "warmup" | "stall"
    int psoWarmupCount = 0;
    float psoWarmupMs = 0.0f;
    int psoStallCount = 0;
    float psoWorstFtMs = 0.0f;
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
        } else if (arg == L"--demo-live") {
            cfg.demoMode = true;
            cfg.demoLive = true;
            if (!tickExplicit) cfg.tickHz = 8.0;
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

HudPayload MakeDemoLivePayload(int tick) {
    HudPayload p{};
    p.title = L"hl2.exe";
    p.status = L"LIVE";
    p.statusBg = Palette::PositiveBg();
    p.statusBorder = Palette::PositiveBorder();
    p.statusFg = Palette::PositiveText();
    p.statusDot = Palette::DotOk();
    p.sources = {
        {L"PM Bridge", L"Ready", Palette::DotOk()},
        {L"HWiNFO", L"Ready", Palette::DotOk()},
    };
    p.stats = {
        {L"DISPLAY", L"388 \u00b7 2.6ms", Palette::GraphDisplay()},
        {L"PRESENT", L"392 \u00b7 2.5ms", Palette::FromHex(0x7CC4FA)},
        {L"PC LAT", L"8.4 ms", Palette::FromHex(0x38BDF8)},
        {L"MODE", L"HW Indep. Flip", Palette::PositiveText()},
    };
    p.graph.enabled = true;
    p.graph.frozen = false;
    p.graph.windowSec = 6.0f;
    p.graph.refMs = 2.55f;
    p.graph.refLabel = L"med 2.6 ms";
    p.graph.yMaxMs = 5.10f;
    p.graph.yMidMs = 2.55f;
    constexpr size_t kN = 240;
    p.graph.pMin.resize(kN);
    p.graph.pMax.resize(kN);
    p.graph.dMin.resize(kN);
    p.graph.dMax.resize(kN);
    float peakClip = 0.0f;
    for (size_t i = 0; i < kN; ++i) {
        const size_t idx = i + static_cast<size_t>(tick * 3);
        const float wave = 2.5f + 0.25f * std::sin(static_cast<float>(idx) * 0.14f);
        p.graph.pMin[i] = wave - 0.1f;
        p.graph.pMax[i] = wave + 0.18f;
        p.graph.dMin[i] = wave - 0.08f;
        p.graph.dMax[i] = wave + 0.15f;
        if (idx % 95 == 40) {
            p.graph.pMax[i] = 19.4f;
            p.graph.dMax[i] = 22.1f;
            peakClip = std::max(peakClip, 22.1f);
        }
    }
    if (peakClip > p.graph.yMaxMs) {
        p.graph.clippedPeakMs = peakClip;
        p.graph.clippedPeakSource = L"display";
    }
    return p;
}

void ReadFloatArray(const json& obj, const char* key, std::vector<float>& out) {
    out.clear();
    if (!obj.contains(key) || !obj[key].is_array()) return;
    const auto& arr = obj[key];
    out.reserve(std::min<size_t>(arr.size(), 512));
    for (const auto& el : arr) {
        if (el.is_number()) {
            const float v = el.get<float>();
            out.push_back((std::isfinite(v) && v > 0.0f) ? v : 0.0f);
        } else {
            out.push_back(0.0f);
        }
        if (out.size() >= 512) break;
    }
}

HudPayload ParseStateJson(const json& j) {
    HudPayload p{};

    if (j.contains("header") && j["header"].is_object()) {
        const auto& h = j["header"];
        if (h.contains("title") && h["title"].is_string()) {
            p.title = Utf8ToWide(h["title"].get<std::string>());
        }
        if (h.contains("status") && h["status"].is_string()) {
            const std::string stRaw = h["status"].get<std::string>();
            const std::string stLow = LowerAscii(TrimAscii(stRaw));
            p.status = Utf8ToWide(stRaw);
            if (stLow == "quick arm") {
                p.statusBg = Palette::QuickArmBg();
                p.statusBorder = Palette::QuickArmBorder();
                p.statusFg = Palette::QuickArmText();
                p.statusDot = Palette::DotQuickArm();
            } else if (stLow == "armed") {
                p.statusBg = Palette::ArmedBg();
                p.statusBorder = Palette::ArmedBorder();
                p.statusFg = Palette::ArmedText();
                p.statusDot = Palette::DotArmed();
            } else if (stLow == "capturing") {
                p.statusBg = Palette::CapturingBg();
                p.statusBorder = Palette::CapturingBorder();
                p.statusFg = Palette::CapturingText();
                p.statusDot = Palette::CapturingText();
            } else if (stLow == "saved" || stLow == "live") {
                p.statusBg = Palette::PositiveBg();
                p.statusBorder = Palette::PositiveBorder();
                p.statusFg = Palette::PositiveText();
                p.statusDot = Palette::DotOk();
            }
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

    auto applySeverityStyle = [](WarningSpec& w, const std::string& sevLow) {
        if (sevLow == "warmup" || sevLow == "info") {
            w.severity = L"warmup";
            w.icon = L"i";
            w.bg = Palette::InfoBg();
            w.border = Palette::InfoBorder();
            w.fg = Palette::InfoText();
        } else if (sevLow == "stall") {
            w.severity = L"stall";
            w.icon = L"!";
            w.bg = Palette::StallBg();
            w.border = Palette::StallBorder();
            w.fg = Palette::StallText();
        } else {
            w.severity = L"warn";
            w.icon = L"!";
        }
    };

    if (j.contains("warning") && j["warning"].is_object()) {
        const auto& wj = j["warning"];
        const std::string sevLow = (wj.contains("severity") && wj["severity"].is_string())
            ? LowerAscii(TrimAscii(wj["severity"].get<std::string>()))
            : std::string{};
        if (sevLow != "none" && wj.contains("text") && wj["text"].is_string()) {
            const std::string wtxt = TrimAscii(wj["text"].get<std::string>());
            if (!wtxt.empty()) {
                WarningSpec w{};
                if (!sevLow.empty()) {
                    applySeverityStyle(w, sevLow);
                }
                w.text = Utf8ToWide(wtxt);
                if (wj.contains("icon") && wj["icon"].is_string()) {
                    const std::string ic = TrimAscii(wj["icon"].get<std::string>());
                    if (!ic.empty()) w.icon = Utf8ToWide(ic);
                }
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

    // Parse compact inline live PSO telemetry (never expands HUD height)
    if (j.contains("pso_severity") && j["pso_severity"].is_string()) {
        const std::string psoSev = LowerAscii(TrimAscii(j["pso_severity"].get<std::string>()));
        if (psoSev == "warmup" || psoSev == "stall" || psoSev == "none") {
            p.psoSeverity = Utf8ToWide(psoSev);
        }
    }
    if (j.contains("pso_warmup_count") && j["pso_warmup_count"].is_number()) {
        p.psoWarmupCount = std::max(0, j["pso_warmup_count"].get<int>());
    }
    if (j.contains("pso_warmup_ms") && j["pso_warmup_ms"].is_number()) {
        const float wms = j["pso_warmup_ms"].get<float>();
        if (std::isfinite(wms) && wms > 0.0f) p.psoWarmupMs = wms;
    }
    if (j.contains("pso_stall_count") && j["pso_stall_count"].is_number()) {
        p.psoStallCount = std::max(0, j["pso_stall_count"].get<int>());
    }
    if (j.contains("pso_worst_ft_ms") && j["pso_worst_ft_ms"].is_number()) {
        const float wf = j["pso_worst_ft_ms"].get<float>();
        if (std::isfinite(wf) && wf > 0.0f) p.psoWorstFtMs = wf;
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

    if (j.contains("graph") && j["graph"].is_object()) {
        const auto& g = j["graph"];
        p.graph.enabled = g.contains("enabled") && g["enabled"].is_boolean()
            ? g["enabled"].get<bool>()
            : true;
        if (g.contains("frozen") && g["frozen"].is_boolean()) {
            p.graph.frozen = g["frozen"].get<bool>();
        }
        if (g.contains("window_s") && g["window_s"].is_number()) {
            const float w = g["window_s"].get<float>();
            if (std::isfinite(w) && w > 0.0f) p.graph.windowSec = w;
        }
        if (g.contains("ref_ms") && g["ref_ms"].is_number()) {
            const float r = g["ref_ms"].get<float>();
            if (std::isfinite(r) && r > 0.0f) p.graph.refMs = r;
        }
        if (g.contains("ref_label") && g["ref_label"].is_string()) {
            p.graph.refLabel = Utf8ToWide(g["ref_label"].get<std::string>());
        }
        if (g.contains("y_max_ms") && g["y_max_ms"].is_number()) {
            const float ym = g["y_max_ms"].get<float>();
            if (std::isfinite(ym) && ym > 0.0f) p.graph.yMaxMs = ym;
        }
        if (g.contains("y_mid_ms") && g["y_mid_ms"].is_number()) {
            const float ymid = g["y_mid_ms"].get<float>();
            if (std::isfinite(ymid) && ymid > 0.0f) p.graph.yMidMs = ymid;
        }
        if (g.contains("clipped_peak_ms") && g["clipped_peak_ms"].is_number()) {
            const float cp = g["clipped_peak_ms"].get<float>();
            if (std::isfinite(cp) && cp > 0.0f) p.graph.clippedPeakMs = cp;
        }
        if (g.contains("clipped_peak_source") && g["clipped_peak_source"].is_string()) {
            p.graph.clippedPeakSource = Utf8ToWide(LowerAscii(g["clipped_peak_source"].get<std::string>()));
        }
        if (g.contains("clipped_peak_is_pso") && g["clipped_peak_is_pso"].is_boolean()) {
            p.graph.clippedPeakIsPso = g["clipped_peak_is_pso"].get<bool>();
        }
        if (g.contains("pso_stall_buckets") && g["pso_stall_buckets"].is_array()) {
            p.graph.psoStallBuckets.reserve(g["pso_stall_buckets"].size());
            for (const auto& item : g["pso_stall_buckets"]) {
                if (item.is_number_integer()) {
                    const int idx = item.get<int>();
                    if (idx >= 0) p.graph.psoStallBuckets.push_back(idx);
                }
            }
        }
        ReadFloatArray(g, "p_min", p.graph.pMin);
        ReadFloatArray(g, "p_max", p.graph.pMax);
        ReadFloatArray(g, "d_min", p.graph.dMin);
        ReadFloatArray(g, "d_max", p.graph.dMax);
    }

    return p;
}

class OverlayApp {
public:
    explicit OverlayApp(const Config& config)
        : m_config(config), m_monitorIndex(config.monitorIndex), m_corner(config.corner), m_scale(config.scale) {
        if (m_config.demoMode) {
            if (m_config.demoLive) {
                m_payload = MakeDemoLivePayload(0);
            } else {
                m_payload = MakeDemoPayload(
                    m_demoShots,
                    m_config.tickHz > 0.0,
                    10.75,
                    17.82,
                    24.1,
                    m_config.demoWarning);
            }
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
        bool hasGraph = false;
        float graphY = 0.0f;
        float graphH = 120.0f;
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
            !makeFormat(L"Consolas", DWRITE_FONT_WEIGHT_SEMI_BOLD, 11.4f, DWRITE_TEXT_ALIGNMENT_LEADING, m_fmtStatValue) ||
            !makeFormat(L"Consolas", DWRITE_FONT_WEIGHT_SEMI_BOLD, 8.4f, DWRITE_TEXT_ALIGNMENT_TRAILING, m_fmtGraphAxis) ||
            !makeFormat(L"Segoe UI", DWRITE_FONT_WEIGHT_SEMI_BOLD, 8.2f, DWRITE_TEXT_ALIGNMENT_LEADING, m_fmtGraphLegend) ||
            !makeFormat(L"Segoe UI", DWRITE_FONT_WEIGHT_BOLD, 9.0f, DWRITE_TEXT_ALIGNMENT_CENTER, m_fmtGraphBadge)) {
            std::fwprintf(stderr, L"Error: failed to create DirectWrite text formats.\n");
            return false;
        }

        // Reusable dashed stroke style for subtle frametime reference line
        const float dashes[] = {3.0f, 3.0f};
        D2D1_STROKE_STYLE_PROPERTIES strokeProps = D2D1::StrokeStyleProperties(
            D2D1_CAP_STYLE_FLAT,
            D2D1_CAP_STYLE_FLAT,
            D2D1_CAP_STYLE_FLAT,
            D2D1_LINE_JOIN_MITER,
            10.0f,
            D2D1_DASH_STYLE_CUSTOM,
            0.0f);
        m_d2dFactory->CreateStrokeStyle(
            &strokeProps,
            dashes,
            static_cast<UINT32>(std::size(dashes)),
            m_dashedStroke.ReleaseAndGetAddressOf());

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

        // 7. Dual-line min/max frametime graph inset (collapses cleanly when disabled)
        if (m_payload.graph.enabled) {
            plan.hasGraph = true;
            curY += 8.0f;
            plan.graphY = curY;
            plan.graphH = 120.0f;
            curY += plan.graphH;
        }

        plan.baseHeight = curY + kCardPadBottomDip;
        return plan;
    }

    static std::wstring FormatAxisMs(float ms) {
        wchar_t buf[24]{};
        if (ms < 20.0f) {
            std::swprintf(buf, std::size(buf), L"%.1f ms", ms);
        } else {
            std::swprintf(buf, std::size(buf), L"%.0f ms", std::round(ms));
        }
        return std::wstring(buf);
    }

    static std::wstring FormatClippedPeakLabel(float ms) {
        wchar_t buf[32]{};
        if (ms >= 100.0f) {
            std::swprintf(buf, std::size(buf), L"\u25B2 %.0f ms", std::round(ms));
        } else {
            std::swprintf(buf, std::size(buf), L"\u25B2 %.1f ms", ms);
        }
        return std::wstring(buf);
    }

    float ResolveGraphYMax(const GraphSpec& g) const {
        if (g.yMaxMs > 0.0f && std::isfinite(g.yMaxMs)) {
            return std::max(4.0f, g.yMaxMs);
        }
        if (g.refMs > 0.0f && std::isfinite(g.refMs)) {
            return std::max(4.0f, 2.0f * g.refMs);
        }
        return 16.67f;
    }

    void DrawFrametimeGraph(float x, float y, float w, float h, const GraphSpec& g) {
        const float yMax = ResolveGraphYMax(g);
        const float yMid = (g.yMidMs > 0.0f && std::isfinite(g.yMidMs)) ? g.yMidMs : (yMax * 0.5f);

        const D2D1_ROUNDED_RECT boxRect = D2D1::RoundedRect(
            D2D1::RectF(x + 0.5f, y + 0.5f, x + w - 0.5f, y + h - 0.5f),
            4.0f,
            4.0f);
        m_brush->SetColor(Palette::GraphBg());
        m_d2dContext->FillRoundedRectangle(boxRect, m_brush.Get());
        m_brush->SetColor(Palette::GraphBorder());
        m_d2dContext->DrawRoundedRectangle(boxRect, m_brush.Get(), 1.0f);

        constexpr float kAxisRightW = 42.0f;
        const float plotL = x + 5.0f;
        const float plotR = x + w - kAxisRightW;
        const float plotT = y + 16.0f;
        const float plotB = y + h - 5.0f;
        const float plotW = std::max(1.0f, plotR - plotL);
        const float plotH = std::max(1.0f, plotB - plotT);

        // Optional right-aligned transient clipped-peak badge in graph header strip
        // Also surfaces `▲ XX.X ms · PSO` when a PSO stall occurred in the visible 6 s window
        float headerRightLimit = x + w - 4.0f;
        const bool isPsoBadge = g.clippedPeakIsPso ||
                                (m_payload.psoSeverity == L"stall" && m_payload.psoWorstFtMs > 0.0f);
        const bool hasClipPeak = (g.clippedPeakMs > yMax && !g.clippedPeakSource.empty());
        const float badgeMs = hasClipPeak
            ? g.clippedPeakMs
            : (isPsoBadge ? m_payload.psoWorstFtMs : 0.0f);

        if (badgeMs > 0.0f) {
            const bool isDisp = (g.clippedPeakSource == L"display");
            std::wstring peakTxt = FormatClippedPeakLabel(badgeMs);
            if (isPsoBadge) {
                peakTxt += L" \u00b7 PSO";
            }
            const float txtW = std::ceil(MeasureTextWidth(peakTxt, m_fmtGraphBadge.Get()));
            const float pillW = std::min(144.0f, txtW + 10.0f);
            const float pillH = 12.5f;
            const float pillX = (x + w - 4.0f) - pillW;
            const float pillY = y + 2.0f;
            const D2D1_COLOR_F pillBg = isPsoBadge
                ? Palette::GraphClipPsoBg()
                : (isDisp ? Palette::GraphClipDisplayBg() : Palette::GraphClipPresentBg());
            const D2D1_COLOR_F pillBd = isPsoBadge
                ? Palette::GraphClipPsoBd()
                : (isDisp ? Palette::GraphClipDisplayBd() : Palette::GraphClipPresentBd());
            const D2D1_COLOR_F pillFg = isPsoBadge
                ? Palette::GraphClipPsoText()
                : (isDisp ? Palette::GraphClipDisplayText() : Palette::GraphClipPresentText());
            const D2D1_COLOR_F pillDot = isPsoBadge
                ? Palette::GraphClipPso()
                : (isDisp ? Palette::GraphClipDisplay() : Palette::GraphClipPresent());
            DrawPill(
                pillX,
                pillY,
                pillW,
                pillH,
                peakTxt,
                pillBg,
                pillBd,
                pillFg,
                false,
                pillDot,
                m_fmtGraphBadge.Get(),
                4.5f);
            headerRightLimit = pillX - 5.0f;
        }

        // Top-left compact legend: Present (blue) + Display (white) + optional ref median
        float lx = plotL;
        m_brush->SetColor(Palette::GraphPresent());
        m_d2dContext->FillRectangle(D2D1::RectF(lx, y + 6.0f, lx + 6.0f, y + 10.0f), m_brush.Get());
        lx += 8.0f;
        m_brush->SetColor(Palette::TextMuted());
        m_d2dContext->DrawTextW(
            L"Present", 7, m_fmtGraphLegend.Get(),
            D2D1::RectF(lx, y + 2.0f, lx + 40.0f, y + 14.0f), m_brush.Get());
        lx += 40.0f;

        m_brush->SetColor(Palette::GraphDisplay());
        m_d2dContext->FillRectangle(D2D1::RectF(lx, y + 6.0f, lx + 6.0f, y + 10.0f), m_brush.Get());
        lx += 8.0f;
        m_brush->SetColor(Palette::TextMuted());
        m_d2dContext->DrawTextW(
            L"Display", 7, m_fmtGraphLegend.Get(),
            D2D1::RectF(lx, y + 2.0f, lx + 42.0f, y + 14.0f), m_brush.Get());
        lx += 44.0f;

        if (!g.refLabel.empty() && lx + 12.0f < headerRightLimit) {
            m_brush->SetColor(Palette::TextSubtle());
            m_d2dContext->DrawTextW(
                g.refLabel.c_str(),
                static_cast<UINT32>(g.refLabel.size()),
                m_fmtGraphLegend.Get(),
                D2D1::RectF(lx, y + 2.0f, headerRightLimit, y + 14.0f),
                m_brush.Get(),
                D2D1_DRAW_TEXT_OPTIONS_CLIP);
        }

        // Right-side compact Y-axis ticks (ceiling, 50% center median, floor)
        const std::wstring topLbl = FormatAxisMs(yMax);
        const std::wstring midLbl = FormatAxisMs(yMid);
        const float centerY = plotT + plotH * 0.5f;
        m_brush->SetColor(Palette::GraphAxisText());
        m_d2dContext->DrawTextW(
            topLbl.c_str(), static_cast<UINT32>(topLbl.size()), m_fmtGraphAxis.Get(),
            D2D1::RectF(plotR + 2.0f, plotT - 5.0f, x + w - 4.0f, plotT + 7.0f), m_brush.Get());
        m_d2dContext->DrawTextW(
            midLbl.c_str(), static_cast<UINT32>(midLbl.size()), m_fmtGraphAxis.Get(),
            D2D1::RectF(plotR + 2.0f, centerY - 6.0f, x + w - 4.0f, centerY + 6.0f), m_brush.Get());
        m_d2dContext->DrawTextW(
            L"0", 1, m_fmtGraphAxis.Get(),
            D2D1::RectF(plotR + 2.0f, plotB - 9.0f, x + w - 4.0f, plotB + 3.0f), m_brush.Get());

        auto mapY = [&](float ms) -> float {
            const float norm = std::clamp(ms / yMax, 0.0f, 1.0f);
            return plotB - norm * plotH;
        };

        m_d2dContext->PushAxisAlignedClip(
            D2D1::RectF(plotL, plotT, plotR, plotB),
            D2D1_ANTIALIAS_MODE_PER_PRIMITIVE);

        // Faint 25% & 75% guides + crisp 50% center median guide
        m_brush->SetColor(WithAlpha(Palette::GraphGrid(), 0.14f));
        for (float frac : {0.25f, 0.75f}) {
            const float gy = std::floor(plotT + plotH * frac) + 0.5f;
            m_d2dContext->DrawLine(
                D2D1::Point2F(plotL, gy),
                D2D1::Point2F(plotR, gy),
                m_brush.Get(),
                0.75f,
                m_dashedStroke.Get());
        }
        m_brush->SetColor(WithAlpha(Palette::GraphGrid(), 0.42f));
        const float midY = std::floor(centerY) + 0.5f;
        m_d2dContext->DrawLine(
            D2D1::Point2F(plotL, midY),
            D2D1::Point2F(plotR, midY),
            m_brush.Get(),
            1.0f,
            m_dashedStroke.Get());

        // Optional secondary median guide when Frame Gen shifts Display median off the 50% center line
        if (g.refMs > 0.0f && g.refMs < yMax) {
            const float refY = std::floor(mapY(g.refMs)) + 0.5f;
            if (std::fabs(refY - midY) > 3.0f) {
                m_brush->SetColor(WithAlpha(Palette::GraphGrid(), 0.28f));
                m_d2dContext->DrawLine(
                    D2D1::Point2F(plotL, refY),
                    D2D1::Point2F(plotR, refY),
                    m_brush.Get(),
                    0.85f,
                    m_dashedStroke.Get());
            }
        }

        const size_t nBuckets = std::max({g.pMax.size(), g.dMax.size(), static_cast<size_t>(1)});
        const float stepX = plotW / static_cast<float>(nBuckets);

        auto drawSeries = [&](const std::vector<float>& mins, const std::vector<float>& maxs,
                              D2D1_COLOR_F color, float lineW, float spanW) {
            const size_t n = maxs.size();
            if (n == 0) return;
            m_brush->SetColor(color);
            bool hasPrev = false;
            float prevX = 0.0f;
            float prevY = 0.0f;
            size_t prevIdx = 0;

            for (size_t i = 0; i < n; ++i) {
                const float hi = maxs[i];
                if (hi <= 0.0f) continue;
                const float lo = (i < mins.size() && mins[i] > 0.0f) ? mins[i] : hi;
                const float cx = plotL + (static_cast<float>(i) + 0.5f) * stepX;
                const float yHi = mapY(hi);
                const float yLo = mapY(lo);
                const float yMidPt = 0.5f * (yHi + yLo);

                if (hasPrev && (i - prevIdx) <= 4) {
                    m_d2dContext->DrawLine(
                        D2D1::Point2F(prevX, prevY),
                        D2D1::Point2F(cx, yMidPt),
                        m_brush.Get(),
                        lineW);
                }
                if (std::fabs(yLo - yHi) >= 0.75f) {
                    m_d2dContext->DrawLine(
                        D2D1::Point2F(cx, yHi),
                        D2D1::Point2F(cx, yLo),
                        m_brush.Get(),
                        spanW);
                }
                prevX = cx;
                prevY = yMidPt;
                prevIdx = i;
                hasPrev = true;
            }
        };

        // Pass 1 (behind): Present Frametime in Back Porch blue (#2E86DE)
        drawSeries(g.pMin, g.pMax, Palette::GraphPresent(), 1.15f, 1.35f);
        // Pass 2 (in front): Display Frametime in crisp white (#FFFFFF)
        drawSeries(g.dMin, g.dMax, Palette::GraphDisplay(), 1.30f, 1.50f);

        // Pass 3 (top border): Per-column clipped spike cap pips (never overflow above plotT)
        std::vector<uint8_t> isPsoBucket(nBuckets, 0);
        for (int idx : g.psoStallBuckets) {
            if (idx >= 0 && static_cast<size_t>(idx) < nBuckets) {
                isPsoBucket[static_cast<size_t>(idx)] = 1;
            }
        }
        const float pipHalfW = std::max(1.4f, stepX * 0.65f);
        for (size_t i = 0; i < nBuckets; ++i) {
            const bool dispClip = (i < g.dMax.size() && g.dMax[i] > yMax);
            const bool presClip = (i < g.pMax.size() && g.pMax[i] > yMax);
            if (!dispClip && !presClip) continue;
            const bool psoClip = (isPsoBucket[i] != 0);
            const float cx = plotL + (static_cast<float>(i) + 0.5f) * stepX;
            const float pipL = std::max(plotL, cx - pipHalfW);
            const float pipR = std::min(plotR, cx + pipHalfW);
            m_brush->SetColor(
                psoClip
                    ? Palette::GraphClipPso()
                    : (dispClip ? Palette::GraphClipDisplay() : Palette::GraphClipPresent()));
            m_d2dContext->FillRectangle(
                D2D1::RectF(pipL, plotT, pipR, plotT + (psoClip ? 3.0f : 2.5f)),
                m_brush.Get());
        }

        m_d2dContext->PopAxisAlignedClip();

        // Subtle GRAPH PAUSED badge when frozen under `During Capture == "freeze_graph"`
        if (g.frozen) {
            m_brush->SetColor(Palette::GraphFrozenScrim());
            m_d2dContext->FillRoundedRectangle(boxRect, m_brush.Get());
            const float bw = 96.0f;
            const float bh = 18.0f;
            const float bx = plotL + (plotW - bw) * 0.5f;
            const float by = plotT + (plotH - bh) * 0.5f;
            DrawPill(
                bx, by, bw, bh,
                L"GRAPH PAUSED",
                Palette::GraphFrozenBg(),
                Palette::GraphFrozenBd(),
                Palette::ArmedText(),
                false,
                Palette::ArmedText(),
                m_fmtGraphBadge.Get(),
                6.0f);
        }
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

            // Compact right-aligned inline blue PSO WARMUP info pill (zero vertical height shift)
            if (m_payload.psoSeverity == L"warmup" && m_payload.psoWarmupCount > 0 && !plan.sources.empty()) {
                wchar_t wBuf[64]{};
                if (m_payload.psoWarmupMs >= 10.0f) {
                    std::swprintf(wBuf, std::size(wBuf), L"PSO WARMUP \u00b7 %d (%.0fms)",
                                  m_payload.psoWarmupCount, std::round(m_payload.psoWarmupMs));
                } else if (m_payload.psoWarmupMs > 0.0f) {
                    std::swprintf(wBuf, std::size(wBuf), L"PSO WARMUP \u00b7 %d (%.1fms)",
                                  m_payload.psoWarmupCount, m_payload.psoWarmupMs);
                } else {
                    std::swprintf(wBuf, std::size(wBuf), L"PSO WARMUP \u00b7 %d",
                                  m_payload.psoWarmupCount);
                }
                const std::wstring warmTxt(wBuf);
                const float txtW = std::ceil(MeasureTextWidth(warmTxt, m_fmtGraphBadge.Get()));
                const float pillH = 15.0f;
                const float pillW = std::min(168.0f, 15.0f + txtW + 6.0f);
                const float pillX = kInnerRight - pillW;
                const float pillY = plan.sources.front().y + 0.5f;

                const D2D1_ROUNDED_RECT wpRect = D2D1::RoundedRect(
                    D2D1::RectF(pillX + 0.5f, pillY + 0.5f, pillX + pillW - 0.5f, pillY + pillH - 0.5f),
                    3.0f,
                    3.0f);
                m_brush->SetColor(Palette::InfoBg());
                m_d2dContext->FillRoundedRectangle(wpRect, m_brush.Get());
                m_brush->SetColor(Palette::InfoBorder());
                m_d2dContext->DrawRoundedRectangle(wpRect, m_brush.Get(), 1.0f);

                const float icx = pillX + 8.0f;
                const float icy = pillY + pillH * 0.5f;
                m_brush->SetColor(Palette::InfoBorder());
                m_d2dContext->FillEllipse(D2D1::Ellipse(D2D1::Point2F(icx, icy), 4.4f, 4.4f), m_brush.Get());
                m_brush->SetColor(Palette::FromHex(0x101828, 1.0f));
                m_d2dContext->DrawTextW(
                    L"i",
                    1,
                    m_fmtGraphBadge.Get(),
                    D2D1::RectF(icx - 4.0f, pillY, icx + 4.0f, pillY + pillH),
                    m_brush.Get());

                m_brush->SetColor(Palette::InfoText());
                m_d2dContext->DrawTextW(
                    warmTxt.c_str(),
                    static_cast<UINT32>(warmTxt.size()),
                    m_fmtGraphBadge.Get(),
                    D2D1::RectF(pillX + 15.0f, pillY, pillX + pillW - 4.0f, pillY + pillH),
                    m_brush.Get(),
                    D2D1_DRAW_TEXT_OPTIONS_CLIP);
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

            // Crisp vector '!' (warn/stall) or 'i' (warmup/info) badge on the left
            const float badgeCx = kCardPadXDip + 13.0f;
            const float badgeCy = plan.warningY + kWarnH * 0.5f;
            m_brush->SetColor(warn.fg);
            m_d2dContext->FillEllipse(D2D1::Ellipse(D2D1::Point2F(badgeCx, badgeCy), 6.2f, 6.2f), m_brush.Get());

            const std::wstring glyph = warn.icon.empty() ? std::wstring(L"!") : warn.icon;
            m_brush->SetColor(Palette::FromHex(0x1A1A1C, 1.0f));
            m_d2dContext->DrawTextW(
                glyph.c_str(),
                static_cast<UINT32>(glyph.size()),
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

        // --- 7. Dual-Line Min/Max Frametime Graph ---
        if (plan.hasGraph) {
            DrawFrametimeGraph(kCardPadXDip, plan.graphY, kInnerW, plan.graphH, m_payload.graph);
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
        if (wasCloaked && !cloak) {
            ReassertTopmost();
            SetTimer(m_hwnd, kTimerZOrderReassertId, kZOrderReassertDelayMs, nullptr);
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
            // Preserve last plotted samples & scale metadata if a frozen state omits bucket arrays
            if (batch.state.graph.enabled && batch.state.graph.frozen &&
                batch.state.graph.dMax.empty() && batch.state.graph.pMax.empty() &&
                m_payload.graph.enabled) {
                batch.state.graph.pMin = m_payload.graph.pMin;
                batch.state.graph.pMax = m_payload.graph.pMax;
                batch.state.graph.dMin = m_payload.graph.dMin;
                batch.state.graph.dMax = m_payload.graph.dMax;
                if (batch.state.graph.refMs <= 0.0f) {
                    batch.state.graph.refMs = m_payload.graph.refMs;
                    batch.state.graph.refLabel = m_payload.graph.refLabel;
                }
                if (batch.state.graph.yMaxMs <= 0.0f) {
                    batch.state.graph.yMaxMs = m_payload.graph.yMaxMs;
                    batch.state.graph.yMidMs = m_payload.graph.yMidMs;
                }
                if (batch.state.graph.clippedPeakMs <= 0.0f) {
                    batch.state.graph.clippedPeakMs = m_payload.graph.clippedPeakMs;
                    batch.state.graph.clippedPeakSource = m_payload.graph.clippedPeakSource;
                }
            }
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
        if (m_config.demoLive) {
            ++m_demoLiveTick;
            m_payload = MakeDemoLivePayload(m_demoLiveTick);
        } else {
            m_demoShots = (m_demoShots % 50) + 1;
            const double phase = static_cast<double>(m_demoShots) * 0.35;
            m_payload = MakeDemoPayload(
                m_demoShots,
                true,
                10.75 + 0.14 * std::sin(phase),
                17.82 + 0.38 * std::cos(phase * 0.7),
                24.1 + 0.4 * std::sin(phase * 0.5),
                m_config.demoWarning);
        }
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
    int m_demoLiveTick = 0;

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
    ComPtr<IDWriteTextFormat> m_fmtGraphAxis;
    ComPtr<IDWriteTextFormat> m_fmtGraphLegend;
    ComPtr<IDWriteTextFormat> m_fmtGraphBadge;
    ComPtr<ID2D1StrokeStyle> m_dashedStroke;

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
