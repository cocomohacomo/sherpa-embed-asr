/**
 * @file polish.cpp
 * @brief Async LLM polish via official llama-server (Windows primary).
 *
 * Discovers tools/llama.cpp/llama-server(.exe) + models/polish/<name>.gguf,
 * starts the server lazily, POSTs /v1/chat/completions, emits
 * ASR_EVENT_POLISHED without blocking Zipformer finals.
 */
#include "sherpa_embed_asr/polish.hpp"
#include "path_util.hpp"
#include "sherpa_embed_asr/engine.hpp"

#include <chrono>
#include <cstring>
#include <fstream>
#include <sstream>
#include <utility>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  include <windows.h>
#  include <winhttp.h>
#  pragma comment(lib, "winhttp.lib")
#  pragma comment(lib, "ws2_32.lib")
#endif

namespace sherpa_embed_asr {
namespace {

bool FileExists(const std::string& path) {
  std::ifstream ifs(FsPath(path));
  return ifs.good();
}

std::string JoinPath(const std::string& a, const std::string& b) {
  if (a.empty()) {
    return b;
  }
  const char sep =
#if defined(_WIN32)
      '\\';
#else
      '/';
#endif
  if (a.back() == '/' || a.back() == '\\') {
    return a + b;
  }
  return a + sep + b;
}

std::string EnvOrEmpty(const char* key) {
  const char* v = std::getenv(key);
  return v ? std::string(v) : std::string();
}

std::string DetectInstallRoot() {
  std::string root = EnvOrEmpty("SHERPA_EMBED_ASR_ROOT");
  if (!root.empty()) {
    return root;
  }
  root = EnvOrEmpty("WDS_INSTALL_ROOT");
  if (!root.empty()) {
    return root;
  }
  return ".";
}

std::string DetectLlamaServer(const std::string& root) {
  std::string env = EnvOrEmpty("ASR_LLAMA_SERVER");
  if (!env.empty() && FileExists(env)) {
    return env;
  }
#if defined(_WIN32)
  const char* name = "llama-server.exe";
#else
  const char* name = "llama-server";
#endif
  const std::string cand =
      JoinPath(JoinPath(root, "tools"), JoinPath("llama.cpp", name));
  if (FileExists(cand)) {
    return cand;
  }
  return {};
}

std::string DetectGguf(const std::string& root) {
  std::string env = EnvOrEmpty("ASR_POLISH_GGUF");
  if (!env.empty() && FileExists(env)) {
    return env;
  }
  const std::string def = JoinPath(
      JoinPath(root, "models/polish"),
      "polish.gguf");
  if (FileExists(def)) {
    return def;
  }
  return {};
}

[[maybe_unused]] std::string JsonEscape(const std::string& s) {
  std::ostringstream o;
  for (unsigned char c : s) {
    switch (c) {
      case '"':
        o << "\\\"";
        break;
      case '\\':
        o << "\\\\";
        break;
      case '\n':
        o << "\\n";
        break;
      case '\r':
        o << "\\r";
        break;
      case '\t':
        o << "\\t";
        break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          o << buf;
        } else {
          o << static_cast<char>(c);
        }
    }
  }
  return o.str();
}

[[maybe_unused]] std::string ExtractJsonStringField(const std::string& json,
                                   const char* key) {
  /* Minimal extractor for choices[0].message.content */
  const std::string needle = std::string("\"") + key + "\"";
  size_t pos = json.find(needle);
  if (pos == std::string::npos) {
    return {};
  }
  pos = json.find(':', pos + needle.size());
  if (pos == std::string::npos) {
    return {};
  }
  pos = json.find('"', pos + 1);
  if (pos == std::string::npos) {
    return {};
  }
  ++pos;
  std::string out;
  while (pos < json.size()) {
    char c = json[pos++];
    if (c == '\\' && pos < json.size()) {
      char n = json[pos++];
      if (n == 'n') {
        out.push_back('\n');
      } else if (n == 'r') {
        out.push_back('\r');
      } else if (n == 't') {
        out.push_back('\t');
      } else {
        out.push_back(n);
      }
    } else if (c == '"') {
      break;
    } else {
      out.push_back(c);
    }
  }
  return out;
}

#if defined(_WIN32)
int PickEphemeralPort() {
  WSADATA wsa;
  WSAStartup(MAKEWORD(2, 2), &wsa);
  SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (s == INVALID_SOCKET) {
    return 18770;
  }
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  if (bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    closesocket(s);
    return 18770;
  }
  int len = sizeof(addr);
  getsockname(s, reinterpret_cast<sockaddr*>(&addr), &len);
  const int port = ntohs(addr.sin_port);
  closesocket(s);
  return port > 0 ? port : 18770;
}

std::string WinHttpPostJson(const std::wstring& host,
                            INTERNET_PORT port,
                            const std::wstring& path,
                            const std::string& body,
                            int timeout_ms) {
  HINTERNET session = WinHttpOpen(L"sherpa-embed-asr-polish/0.1",
                                  WINHTTP_ACCESS_TYPE_NO_PROXY,
                                  WINHTTP_NO_PROXY_NAME,
                                  WINHTTP_NO_PROXY_BYPASS, 0);
  if (!session) {
    return {};
  }
  WinHttpSetTimeouts(session, timeout_ms, timeout_ms, timeout_ms, timeout_ms);
  HINTERNET conn =
      WinHttpConnect(session, host.c_str(), port, 0);
  if (!conn) {
    WinHttpCloseHandle(session);
    return {};
  }
  HINTERNET req = WinHttpOpenRequest(
      conn, L"POST", path.c_str(), nullptr, WINHTTP_NO_REFERER,
      WINHTTP_DEFAULT_ACCEPT_TYPES, 0);
  if (!req) {
    WinHttpCloseHandle(conn);
    WinHttpCloseHandle(session);
    return {};
  }
  std::wstring headers =
      L"Content-Type: application/json; charset=utf-8\r\n";
  BOOL ok = WinHttpSendRequest(
      req, headers.c_str(), static_cast<DWORD>(-1),
      (LPVOID)body.data(), static_cast<DWORD>(body.size()),
      static_cast<DWORD>(body.size()), 0);
  if (!ok || !WinHttpReceiveResponse(req, nullptr)) {
    WinHttpCloseHandle(req);
    WinHttpCloseHandle(conn);
    WinHttpCloseHandle(session);
    return {};
  }
  std::string response;
  DWORD avail = 0;
  while (WinHttpQueryDataAvailable(req, &avail) && avail > 0) {
    std::string chunk(avail, '\0');
    DWORD read = 0;
    if (!WinHttpReadData(req, chunk.data(), avail, &read)) {
      break;
    }
    chunk.resize(read);
    response += chunk;
  }
  WinHttpCloseHandle(req);
  WinHttpCloseHandle(conn);
  WinHttpCloseHandle(session);
  return response;
}
#endif

}  // namespace

bool PolishAssetsAvailable() {
  const std::string root = DetectInstallRoot();
  return !DetectLlamaServer(root).empty() && !DetectGguf(root).empty();
}

const char* PolishStageName(AsrPolishLevel level) {
  switch (level) {
    case ASR_POLISH_FILLER:
      return "filler";
    case ASR_POLISH_NORMALIZE:
      return "normalize";
    case ASR_POLISH_SUMMARIZE:
      return "summarize";
    case ASR_POLISH_CLEAN:
      return "clean";
    case ASR_POLISH_FORMAL:
      return "formal";
    case ASR_POLISH_KEBA:
    default:
      return "keba";
  }
}

const char* PolishSystemPrompt(AsrPolishLevel level) {
  /* Single-line UTF-8 literals (MSVC /utf-8). */
  switch (level) {
    case ASR_POLISH_FILLER:
      return u8"あなたは日本語音声認識のフィラー除去担当です。「えー」「あー」「あのー」「まぁ」「そのー」など意味を持たないフィラー・感嘆のみを取り除きます。内容語は残し、フィラー除去後の本文だけを出力し、説明は書かないでください。";
    case ASR_POLISH_NORMALIZE:
      return u8"あなたは日本語音声認識の正文化担当です。話し言葉を読みやすい書き言葉に整え、句読点・漢字仮名遣いを整えます。話者の意図と事実・固有名詞は変えず、正文化後の本文だけを出力し、説明は書かないでください。";
    case ASR_POLISH_SUMMARIZE:
      return u8"あなたは日本語の会議・発話ログの要約担当です。与えられた認識テキストを簡潔に要約し、箇条書きを優先します。推測で事実を足さず、要約本文だけを出力し、説明は書かないでください。";
    case ASR_POLISH_KEBA:
    default:
      return u8"あなたは日本語音声認識のケバ取り担当です。言い直し・言い淀み・重複・途中で止まった断片だけを取り除き、意味のある発話内容は残します。語順・固有名詞・事実は変えず、ケバ取り後の本文だけを出力し、説明は書かないでください。";
  }
}

PolishRuntime::~PolishRuntime() { Shutdown(); }

bool PolishRuntime::Init(Engine* engine, bool lazy_unload, double idle_unload_sec) {
  engine_ = engine;
  lazy_unload_ = lazy_unload;
  idle_unload_sec_ = idle_unload_sec;
  const std::string root = DetectInstallRoot();
  server_bin_ = DetectLlamaServer(root);
  gguf_path_ = DetectGguf(root);
  assets_ok_ = !server_bin_.empty() && !gguf_path_.empty();
  if (!assets_ok_) {
    return false;
  }
#if defined(_WIN32)
  const auto slash = server_bin_.find_last_of("\\/");
  work_dir_ = (slash == std::string::npos)
                  ? "."
                  : server_bin_.substr(0, slash);
#else
  const auto slash = server_bin_.find_last_of('/');
  work_dir_ = (slash == std::string::npos)
                  ? "."
                  : server_bin_.substr(0, slash);
#endif
  stop_ = false;
  worker_ = std::thread([this] { WorkerMain(); });
  return true;
}

void PolishRuntime::Shutdown() {
  stop_ = true;
  cv_.notify_all();
  if (worker_.joinable()) {
    worker_.join();
  }
  std::lock_guard<std::mutex> lock(server_mu_);
  StopServerLocked();
}

bool PolishRuntime::Enqueue(AsrPolishLevel level,
                            const std::string& text,
                            double t0_sec,
                            double t1_sec) {
  if (!assets_ok_ || !engine_ || text.empty() ||
      level == ASR_POLISH_OFF) {
    return false;
  }
  {
    std::lock_guard<std::mutex> lock(mu_);
    queue_.push_back(Job{level, text, t0_sec, t1_sec});
  }
  cv_.notify_one();
  return true;
}

void PolishRuntime::WorkerMain() {
  while (!stop_) {
    Job job;
    bool idle_unload = false;
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait_for(lock, std::chrono::milliseconds(500), [this] {
        return stop_ || !queue_.empty();
      });
      if (stop_ && queue_.empty()) {
        break;
      }
      if (queue_.empty()) {
        /* python _maybe_unload_idle: free the LLM's memory when unused */
        if (lazy_unload_ && used_ &&
            std::chrono::duration<double>(std::chrono::steady_clock::now() - last_used_).count() >=
                idle_unload_sec_) {
          used_ = false;
          idle_unload = true;
        }
      } else {
        job = std::move(queue_.front());
        queue_.pop_front();
      }
    }
    if (idle_unload) {
      std::lock_guard<std::mutex> lock(server_mu_);
      StopServerLocked();
      continue;
    }
    if (job.text.empty()) continue;

    std::string out = job.text;
    std::string err;
#if defined(_WIN32)
    int port = 0;
    bool server_ok = false;
    {
      /* not mu_: Enqueue keeps accepting jobs while the server starts */
      std::lock_guard<std::mutex> lock(server_mu_);
      server_ok = EnsureServerLocked();
      port = server_port_;
    }
    if (!server_ok) {
      err = "llama-server start failed";
    } else {
      /* Presets run their stages in order (python polish_level chains). */
      std::vector<AsrPolishLevel> stages{job.level};
      if (job.level == ASR_POLISH_CLEAN) stages = {ASR_POLISH_KEBA, ASR_POLISH_FILLER};
      if (job.level == ASR_POLISH_FORMAL) stages = {ASR_POLISH_KEBA, ASR_POLISH_FILLER, ASR_POLISH_NORMALIZE};
      for (AsrPolishLevel stage : stages) {
        const std::string next = ChatComplete(port, PolishSystemPrompt(stage), out,
                                              stage == ASR_POLISH_SUMMARIZE ? 512 : 256);
        if (next.empty()) {
          err = std::string("empty polish response (") + PolishStageName(stage) + ")";
          break;
        }
        out = next;
      }
    }
#else
    err = "polish runtime is Windows-primary in this build";
#endif
    {
      std::lock_guard<std::mutex> lock(mu_);
      last_used_ = std::chrono::steady_clock::now();
      used_ = true;
    }
    if (engine_) {
      engine_->EmitPolished(job.level, out, job.text, job.t0, job.t1, err);
    }
  }
  std::lock_guard<std::mutex> lock(server_mu_);
  StopServerLocked();
}

#if defined(_WIN32)
bool PolishRuntime::EnsureServerLocked() {
  if (process_handle_ != nullptr) {
    DWORD code = STILL_ACTIVE;
    GetExitCodeProcess(static_cast<HANDLE>(process_handle_), &code);
    if (code == STILL_ACTIVE) {
      return true;
    }
    StopServerLocked();
  }
  server_port_ = PickEphemeralPort();
  std::ostringstream cmd;
  cmd << "\"" << server_bin_ << "\""
      << " -m \"" << gguf_path_ << "\""
      << " --host 127.0.0.1 --port " << server_port_
      << " -c " << n_ctx_ << " -t " << n_threads_
      << " --jinja --reasoning off --no-reasoning-preserve --log-disable";

  STARTUPINFOA si{};
  si.cb = sizeof(si);
  PROCESS_INFORMATION pi{};
  std::string cmdline = cmd.str();
  BOOL ok = CreateProcessA(
      nullptr, cmdline.data(), nullptr, nullptr, FALSE,
      CREATE_NO_WINDOW, nullptr,
      work_dir_.empty() ? nullptr : work_dir_.c_str(), &si, &pi);
  if (!ok) {
    return false;
  }
  process_handle_ = pi.hProcess;
  thread_handle_ = pi.hThread;
  return WaitServerReady(server_port_, 120000);
}

void PolishRuntime::StopServerLocked() {
  if (process_handle_) {
    TerminateProcess(static_cast<HANDLE>(process_handle_), 1);
    WaitForSingleObject(static_cast<HANDLE>(process_handle_), 5000);
    CloseHandle(static_cast<HANDLE>(process_handle_));
    process_handle_ = nullptr;
  }
  if (thread_handle_) {
    CloseHandle(static_cast<HANDLE>(thread_handle_));
    thread_handle_ = nullptr;
  }
  server_port_ = 0;
}

bool PolishRuntime::WaitServerReady(int port, int timeout_ms) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    if (stop_) {
      return false;
    }
    HINTERNET session = WinHttpOpen(L"sherpa-embed-asr-polish/0.1",
                                    WINHTTP_ACCESS_TYPE_NO_PROXY,
                                    WINHTTP_NO_PROXY_NAME,
                                    WINHTTP_NO_PROXY_BYPASS, 0);
    if (!session) {
      Sleep(200);
      continue;
    }
    WinHttpSetTimeouts(session, 500, 500, 500, 500);
    HINTERNET conn =
        WinHttpConnect(session, L"127.0.0.1", static_cast<INTERNET_PORT>(port),
                       0);
    if (!conn) {
      WinHttpCloseHandle(session);
      Sleep(200);
      continue;
    }
    HINTERNET req = WinHttpOpenRequest(
        conn, L"GET", L"/health", nullptr, WINHTTP_NO_REFERER,
        WINHTTP_DEFAULT_ACCEPT_TYPES, 0);
    BOOL ok = req && WinHttpSendRequest(req, WINHTTP_NO_ADDITIONAL_HEADERS, 0,
                                        WINHTTP_NO_REQUEST_DATA, 0, 0, 0) &&
              WinHttpReceiveResponse(req, nullptr);
    if (req) {
      WinHttpCloseHandle(req);
    }
    WinHttpCloseHandle(conn);
    WinHttpCloseHandle(session);
    if (ok) {
      return true;
    }
    Sleep(250);
  }
  return false;
}

std::string PolishRuntime::ChatComplete(int port,
                                        const std::string& system,
                                        const std::string& user,
                                        int max_tokens) {
  std::ostringstream body;
  body << "{\"messages\":["
       << "{\"role\":\"system\",\"content\":\"" << JsonEscape(system)
       << "\"},"
       << "{\"role\":\"user\",\"content\":\"" << JsonEscape(user) << "\"}"
       << "],\"temperature\":0.2,\"max_tokens\":" << max_tokens << "}";
  const std::string resp =
      WinHttpPostJson(L"127.0.0.1", static_cast<INTERNET_PORT>(port),
                      L"/v1/chat/completions", body.str(), 180000);
  if (resp.empty()) {
    return {};
  }
  std::string content = ExtractJsonStringField(resp, "content");
  /* Prefer last content field (message.content). */
  size_t pos = 0;
  std::string last;
  while (true) {
    const std::string key = "\"content\"";
    pos = resp.find(key, pos);
    if (pos == std::string::npos) {
      break;
    }
    std::string piece = ExtractJsonStringField(resp.substr(pos), "content");
    if (!piece.empty()) {
      last = piece;
    }
    pos += key.size();
  }
  return last.empty() ? content : last;
}
#else
bool PolishRuntime::EnsureServerLocked() { return false; }
void PolishRuntime::StopServerLocked() {}
bool PolishRuntime::WaitServerReady(int, int) { return false; }
std::string PolishRuntime::ChatComplete(int, const std::string&,
                                        const std::string&, int) {
  return {};
}
#endif

}  // namespace sherpa_embed_asr

/* ---- C ABI (available) — request lives in c_api.cpp with AsrEngine ---- */

extern "C" {

ASR_API int asr_polish_available(void) {
  return sherpa_embed_asr::PolishAssetsAvailable() ? 1 : 0;
}

}  /* extern "C" */
