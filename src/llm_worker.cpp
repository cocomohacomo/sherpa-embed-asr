/**
 * @file llm_worker.cpp
 * @brief LlmWorker: llama-server process + loopback HTTP, Windows and POSIX.
 */
#include "sherpa_embed_asr/llm_worker.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <utility>
#include <vector>

#include "path_util.hpp"
#include "sherpa_embed_asr/json_lite.hpp"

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
#  pragma comment(lib, "ws2_32.lib")
using SocketHandle = SOCKET;
#  define SEA_BAD_SOCKET INVALID_SOCKET
#  define SEA_CLOSE_SOCKET closesocket
#else
#  include <arpa/inet.h>
#  include <netinet/in.h>
#  include <signal.h>
#  include <sys/socket.h>
#  include <sys/time.h>
#  include <sys/types.h>
#  include <sys/wait.h>
#  include <unistd.h>
using SocketHandle = int;
#  define SEA_BAD_SOCKET (-1)
#  define SEA_CLOSE_SOCKET ::close
#endif

namespace sherpa_embed_asr {
namespace {

bool FileExists(const std::string& path) {
  std::ifstream ifs(FsPath(path));
  return ifs.good();
}

std::string Env(const char* key) {
  const char* v = std::getenv(key);
  return v ? std::string(v) : std::string();
}

std::string Join(const std::string& a, const std::string& b) {
  if (a.empty()) return b;
#if defined(_WIN32)
  const char sep = '\\';
#else
  const char sep = '/';
#endif
  return (a.back() == '/' || a.back() == '\\') ? a + b : a + sep + b;
}

void SleepMs(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

/* Winsock is reference counted: one init per worker thread use. */
struct NetInit {
#if defined(_WIN32)
  bool ok = false;
  NetInit() {
    WSADATA wsa;
    ok = WSAStartup(MAKEWORD(2, 2), &wsa) == 0;
  }
  ~NetInit() {
    if (ok) WSACleanup();
  }
#endif
};

int PickPort() {
  [[maybe_unused]] NetInit net;
  SocketHandle s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (s == SEA_BAD_SOCKET) return 18770;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  int port = 18770;
  if (bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
#if defined(_WIN32)
    int len = sizeof(addr);
#else
    socklen_t len = sizeof(addr);
#endif
    if (getsockname(s, reinterpret_cast<sockaddr*>(&addr), &len) == 0) port = ntohs(addr.sin_port);
  }
  SEA_CLOSE_SOCKET(s);
  return port > 0 ? port : 18770;
}

/* Minimal HTTP/1.1 over loopback (Connection: close). status < 0: no answer. */
int HttpRequest(int port, const std::string& method, const std::string& path, const std::string& body,
                int timeout_ms, std::string* response_body) {
  [[maybe_unused]] NetInit net;
  SocketHandle s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (s == SEA_BAD_SOCKET) return -1;
#if defined(_WIN32)
  DWORD tv = static_cast<DWORD>(timeout_ms);
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
  setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
#else
  timeval tv{};
  tv.tv_sec = timeout_ms / 1000;
  tv.tv_usec = (timeout_ms % 1000) * 1000;
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    SEA_CLOSE_SOCKET(s);
    return -1;
  }
  std::ostringstream req;
  req << method << " " << path << " HTTP/1.1\r\nHost: 127.0.0.1:" << port << "\r\nConnection: close\r\n";
  if (!body.empty() || method == "POST")
    req << "Content-Type: application/json; charset=utf-8\r\nContent-Length: " << body.size() << "\r\n";
  req << "\r\n" << body;
  const std::string out = req.str();
  size_t sent = 0;
  while (sent < out.size()) {
    const int n = static_cast<int>(send(s, out.data() + sent, static_cast<int>(out.size() - sent), 0));
    if (n <= 0) {
      SEA_CLOSE_SOCKET(s);
      return -1;
    }
    sent += static_cast<size_t>(n);
  }
  std::string resp;
  char buf[8192];
  for (;;) {
    const int n = static_cast<int>(recv(s, buf, sizeof(buf), 0));
    if (n <= 0) break;
    resp.append(buf, static_cast<size_t>(n));
  }
  SEA_CLOSE_SOCKET(s);
  const size_t sp = resp.find(' ');
  const size_t hdr_end = resp.find("\r\n\r\n");
  if (sp == std::string::npos || hdr_end == std::string::npos) return -1;
  const int status = std::atoi(resp.c_str() + sp + 1);
  std::string payload = resp.substr(hdr_end + 4);
  /* chunked transfer (llama-server may use it): join the chunks */
  std::string headers = resp.substr(0, hdr_end);
  for (char& c : headers) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (headers.find("transfer-encoding: chunked") != std::string::npos) {
    std::string joined;
    size_t pos = 0;
    while (pos < payload.size()) {
      const size_t eol = payload.find("\r\n", pos);
      if (eol == std::string::npos) break;
      const size_t len = std::strtoul(payload.substr(pos, eol - pos).c_str(), nullptr, 16);
      if (len == 0) break;
      joined += payload.substr(eol + 2, len);
      pos = eol + 2 + len + 2;
    }
    payload = joined;
  }
  if (response_body) *response_body = payload;
  return status;
}

}  // namespace

std::string ChatContentFromResponse(const std::string& response) {
  json::JsonValue root;
  std::string err;
  json::JsonReader reader(response);
  if (!reader.Parse(&root, &err)) return {};
  const json::JsonValue* choices = root.Get("choices");
  if (!choices || choices->kind != json::JsonValue::kArray || choices->items.empty()) return {};
  const json::JsonValue* msg = choices->items.front().Get("message");
  const json::JsonValue* content = msg ? msg->Get("content") : nullptr;
  return content && content->kind == json::JsonValue::kString ? content->str : std::string();
}

std::string JsonEscapeString(const std::string& s) {
  std::string o;
  for (unsigned char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if (c < 0x20) {
          char b[8];
          std::snprintf(b, sizeof(b), "\\u%04x", c);
          o += b;
        } else {
          o.push_back(static_cast<char>(c));
        }
    }
  }
  return o;
}

std::string LlmInstallRoot() {
  std::string root = Env("SHERPA_EMBED_ASR_ROOT");
  if (root.empty()) root = Env("WDS_INSTALL_ROOT");
  return root.empty() ? std::string(".") : root;
}

std::string FindLlamaServer(const std::string& root) {
  const std::string env = Env("ASR_LLAMA_SERVER");
  if (!env.empty() && FileExists(env)) return env;
#if defined(_WIN32)
  const char* name = "llama-server.exe";
#else
  const char* name = "llama-server";
#endif
  const std::string cand = Join(Join(Join(root, "tools"), "llama.cpp"), name);
  return FileExists(cand) ? cand : std::string();
}

bool LlmWorker::Init(LlmWorkerOptions opt) {
  Shutdown();
  opt_ = std::move(opt);
  if (opt_.server_bin.empty() || opt_.model.empty() || !FileExists(opt_.server_bin) || !FileExists(opt_.model))
    return false;
  stop_ = false;
  thread_ = std::thread([this] { Main(); });
  started_ = true;
  return true;
}

void LlmWorker::Shutdown() {
  stop_ = true;
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
  started_ = false;
}

bool LlmWorker::Enqueue(std::string system, std::string user, int max_tokens, Done done) {
  if (!started_) return false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    queue_.push_back(Job{std::move(system), std::move(user), max_tokens, std::move(done)});
  }
  cv_.notify_one();
  return true;
}

void LlmWorker::Main() {
  while (!stop_) {
    Job job;
    bool idle_unload = false;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait_for(lk, std::chrono::milliseconds(500), [this] { return stop_ || !queue_.empty(); });
      if (stop_) break;
      if (queue_.empty()) {
        /* python _maybe_unload_idle: free the LLM's memory when unused */
        if (opt_.lazy_unload && used_ &&
            std::chrono::duration<double>(std::chrono::steady_clock::now() - last_used_).count() >=
                opt_.idle_unload_sec) {
          used_ = false;
          idle_unload = true;
        }
      } else {
        job = std::move(queue_.front());
        queue_.pop_front();
      }
    }
    if (idle_unload) {
      StopServer();
      continue;
    }
    if (!job.done) continue;
    std::string err;
    std::string out;
    if (!EnsureServer()) {
      err = "llama-server start failed";
    } else {
      out = Chat(job.system, job.user, job.max_tokens, &err);
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      last_used_ = std::chrono::steady_clock::now();
      used_ = true;
    }
    job.done(out, err);
  }
  /* jobs left at shutdown are dropped: the engine is going away */
  StopServer();
}

bool LlmWorker::EnsureServer() {
  if (port_ > 0) {
#if defined(_WIN32)
    DWORD code = STILL_ACTIVE;
    GetExitCodeProcess(static_cast<HANDLE>(process_), &code);
    if (code == STILL_ACTIVE) return true;
#else
    int status = 0;
    if (pid_ > 0 && waitpid(static_cast<pid_t>(pid_), &status, WNOHANG) == 0) return true;
    pid_ = 0;
#endif
    StopServer();
  }
  port_ = PickPort();
  std::vector<std::string> args = {opt_.server_bin, "-m", opt_.model, "--host", "127.0.0.1",
                                   "--port", std::to_string(port_), "-c", std::to_string(opt_.n_ctx),
                                   "-t", std::to_string(opt_.n_threads), "--jinja", "--reasoning", "off",
                                   "--no-reasoning-preserve", "--log-disable"};
#if defined(_WIN32)
  std::string cmd;
  for (const auto& a : args) cmd += (cmd.empty() ? "" : " ") + std::string("\"") + a + "\"";
  /* paths are UTF-8 (asr_c_api.h): the A-API would read them in the ANSI code page */
  std::wstring cmdline = FsPath(cmd).wstring();
  const std::string bin = opt_.server_bin;
  const size_t slash = bin.find_last_of("\\/");
  const std::wstring dir = slash == std::string::npos ? std::wstring() : FsPath(bin.substr(0, slash)).wstring();
  STARTUPINFOW si{};
  si.cb = sizeof(si);
  PROCESS_INFORMATION pi{};
  if (!CreateProcessW(nullptr, cmdline.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr,
                      dir.empty() ? nullptr : dir.c_str(), &si, &pi)) {
    port_ = 0;
    return false;
  }
  CloseHandle(pi.hThread);
  process_ = pi.hProcess;
#else
  std::vector<char*> argv;
  for (auto& a : args) argv.push_back(&a[0]);
  argv.push_back(nullptr);
  const pid_t pid = fork();
  if (pid < 0) {
    port_ = 0;
    return false;
  }
  if (pid == 0) {
    execv(argv[0], argv.data());
    _exit(127);
  }
  pid_ = pid;
#endif
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(opt_.start_timeout_ms);
  while (std::chrono::steady_clock::now() < deadline && !stop_) {
    if (HttpRequest(port_, "GET", "/health", "", 500, nullptr) == 200) return true;
    SleepMs(200);
  }
  StopServer();
  return false;
}

void LlmWorker::StopServer() {
#if defined(_WIN32)
  if (process_) {
    TerminateProcess(static_cast<HANDLE>(process_), 1);
    WaitForSingleObject(static_cast<HANDLE>(process_), 5000);
    CloseHandle(static_cast<HANDLE>(process_));
    process_ = nullptr;
  }
#else
  if (pid_ > 0) {
    kill(static_cast<pid_t>(pid_), SIGTERM);
    int status = 0;
    for (int i = 0; i < 50 && waitpid(static_cast<pid_t>(pid_), &status, WNOHANG) == 0; ++i) SleepMs(100);
    if (waitpid(static_cast<pid_t>(pid_), &status, WNOHANG) == 0) {
      kill(static_cast<pid_t>(pid_), SIGKILL);
      waitpid(static_cast<pid_t>(pid_), &status, 0);
    }
    pid_ = 0;
  }
#endif
  port_ = 0;
}

std::string LlmWorker::Chat(const std::string& system, const std::string& user, int max_tokens,
                            std::string* err) {
  std::ostringstream body;
  body << "{\"messages\":[{\"role\":\"system\",\"content\":\"" << JsonEscapeString(system)
       << "\"},{\"role\":\"user\",\"content\":\"" << JsonEscapeString(user)
       << "\"}],\"temperature\":0.0,\"max_tokens\":" << max_tokens << "}";
  std::string resp;
  const int status = HttpRequest(port_, "POST", "/v1/chat/completions", body.str(), 180000, &resp);
  if (status != 200) {
    if (err) *err = "llama-server HTTP " + std::to_string(status);
    return {};
  }
  std::string text = ChatContentFromResponse(resp);
  if (text.empty() && err) *err = "empty response";
  return text;
}

}  // namespace sherpa_embed_asr
