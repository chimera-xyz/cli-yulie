#include "chat.h"
#include "common.h"
#include "arg.h"
#include "console.h"

#include "server-context.h"
#include "server-task.h"

#define JSON_ASSERT GGML_ASSERT
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <set>
#include <signal.h>
#include <thread>
#include <vector>

#if defined(__APPLE__) && defined(__MACH__)
#include <mach-o/dyld.h>
#elif defined(__linux__)
#include <unistd.h>
#endif

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

namespace fs = std::filesystem;

const char * YULIE_ASCII_LOGO = R"(
██    ██ ██    ██ ██      ██ ███████
 ██  ██  ██    ██ ██      ██ ██
  ████   ██    ██ ██      ██ █████
   ██    ██    ██ ██      ██ ██
   ██     ██████  ███████ ██ ███████
)";

const char * YULIE_DEFAULT_SYSTEM_PROMPT =
    "Anda adalah Yulie AI, asisten internal Yulie Sekuritas Indonesia. "
    "Jawab ringkas, profesional, akurat, dan utamakan Bahasa Indonesia "
    "kecuali pengguna meminta bahasa lain.";

const char * YULIE_AUTODETECT_SENTINEL = "__yulie_autodetect__.gguf";

static constexpr int YULIE_CONFIG_VERSION = 1;
static constexpr size_t FILE_GLOB_MAX_RESULTS = 100;
static constexpr int YULIE_MODEL_SCAN_DEPTH = 3;
static constexpr uintmax_t YULIE_MIN_MODEL_BYTES = 16ull * 1024ull * 1024ull;

static std::atomic<bool> g_is_interrupted = false;
static std::vector<std::string> g_model_completion_tokens;

static bool should_stop() {
    return g_is_interrupted.load();
}

#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__)) || defined(_WIN32)
static void signal_handler(int) {
    if (g_is_interrupted.load()) {
        fprintf(stdout, "\033[0m\n");
        fflush(stdout);
        std::exit(130);
    }
    g_is_interrupted.store(true);
}
#endif

struct yulie_model_entry {
    std::string id;
    std::string name;
    std::string path;
};

struct yulie_config {
    int version = YULIE_CONFIG_VERSION;
    std::string active_model;
    std::string system_prompt = YULIE_DEFAULT_SYSTEM_PROMPT;
    std::vector<std::string> scan_paths;
    std::vector<yulie_model_entry> models;
};

static std::string to_lower_ascii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return value;
}

static std::string path_compare_key(const std::string & value) {
#if defined(_WIN32)
    return to_lower_ascii(value);
#else
    return value;
#endif
}

static std::string slugify(std::string_view value) {
    std::string out;
    out.reserve(value.size());

    bool dash_pending = false;
    for (unsigned char ch : value) {
        if (std::isalnum(ch)) {
            if (dash_pending && !out.empty()) {
                out.push_back('-');
            }
            out.push_back(static_cast<char>(std::tolower(ch)));
            dash_pending = false;
        } else {
            dash_pending = true;
        }
    }

    if (out.empty()) {
        out = "model";
    }

    return out;
}

static std::string get_env_or_empty(const char * key) {
    const char * value = std::getenv(key);
    return value ? value : "";
}

static fs::path get_user_home_dir() {
#if defined(_WIN32)
    std::string home = get_env_or_empty("USERPROFILE");
    if (home.empty()) {
        std::string drive = get_env_or_empty("HOMEDRIVE");
        std::string path = get_env_or_empty("HOMEPATH");
        home = drive + path;
    }
#else
    std::string home = get_env_or_empty("HOME");
#endif
    if (home.empty()) {
        return fs::current_path();
    }
    return fs::path(home);
}

static std::string expand_percent_vars(const std::string & input) {
    std::string output = input;
    size_t pos = 0;
    while ((pos = output.find('%', pos)) != std::string::npos) {
        size_t end = output.find('%', pos + 1);
        if (end == std::string::npos) {
            break;
        }

        std::string key = output.substr(pos + 1, end - pos - 1);
        if (key.empty()) {
            pos = end + 1;
            continue;
        }

        std::string value = get_env_or_empty(key.c_str());
        output.replace(pos, end - pos + 1, value);
        pos += value.size();
    }

    return output;
}

static fs::path expand_user_path(const std::string & raw_path) {
    if (raw_path.empty()) {
        return {};
    }

    std::string expanded = expand_percent_vars(raw_path);
    if (!expanded.empty() && expanded[0] == '~') {
        expanded = (get_user_home_dir() / expanded.substr(1)).string();
    }

    return fs::path(expanded);
}

static std::string normalize_path(const std::string & raw_path) {
    if (raw_path.empty()) {
        return "";
    }

    std::error_code ec;
    fs::path path = expand_user_path(raw_path);
    if (path.empty()) {
        return "";
    }

    if (path.is_relative()) {
        path = fs::absolute(path, ec);
        if (ec) {
            ec.clear();
            path = fs::current_path() / path;
        }
    }

    fs::path normalized = fs::weakly_canonical(path, ec);
    if (ec) {
        ec.clear();
        normalized = path.lexically_normal();
    }

    return normalized.string();
}

static bool is_usable_model_file(const fs::path & path) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec) || ec) {
        return false;
    }

    if (to_lower_ascii(path.extension().string()) != ".gguf") {
        return false;
    }

    const std::string file_name = to_lower_ascii(path.filename().string());
    if (string_starts_with(file_name, "ggml-vocab-")) {
        return false;
    }

    const auto file_size = fs::file_size(path, ec);
    if (ec || file_size < YULIE_MIN_MODEL_BYTES) {
        return false;
    }

    return true;
}

static std::string display_name_from_path(const std::string & model_path) {
    return fs::path(model_path).stem().string();
}

static fs::path get_executable_path() {
#if defined(_WIN32)
    std::vector<char> buffer(MAX_PATH);
    DWORD size = 0;
    while (true) {
        size = GetModuleFileNameA(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (size == 0) {
            return fs::current_path() / "yulie";
        }
        if (size < buffer.size()) {
            return fs::path(std::string(buffer.data(), size));
        }
        buffer.resize(buffer.size() * 2);
    }
#elif defined(__APPLE__) && defined(__MACH__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::vector<char> buffer(size + 1, '\0');
    if (_NSGetExecutablePath(buffer.data(), &size) != 0) {
        return fs::current_path() / "yulie";
    }
    return fs::path(buffer.data());
#elif defined(__linux__)
    std::vector<char> buffer(4096, '\0');
    const ssize_t len = readlink("/proc/self/exe", buffer.data(), buffer.size() - 1);
    if (len <= 0) {
        return fs::current_path() / "yulie";
    }
    buffer[static_cast<size_t>(len)] = '\0';
    return fs::path(buffer.data());
#else
    return fs::current_path() / "yulie";
#endif
}

static fs::path get_yulie_home_dir() {
    const std::string explicit_home = get_env_or_empty("YULIE_HOME");
    if (!explicit_home.empty()) {
        return expand_user_path(explicit_home);
    }

#if defined(_WIN32)
    std::string local_app_data = get_env_or_empty("LOCALAPPDATA");
    if (local_app_data.empty()) {
        local_app_data = get_env_or_empty("APPDATA");
    }
    if (!local_app_data.empty()) {
        return fs::path(local_app_data) / "YulieCLI";
    }
    return get_user_home_dir() / "AppData" / "Local" / "YulieCLI";
#else
    return get_user_home_dir() / ".yulie";
#endif
}

static std::vector<std::string> split_env_paths(const std::string & raw) {
    std::vector<std::string> output;
    if (raw.empty()) {
        return output;
    }

#if defined(_WIN32)
    const char separator = ';';
#else
    const char separator = ':';
#endif

    size_t start = 0;
    while (start <= raw.size()) {
        const size_t pos = raw.find(separator, start);
        std::string item = raw.substr(start, pos == std::string::npos ? std::string::npos : pos - start);
        item = string_strip(item);
        if (!item.empty()) {
            output.push_back(item);
        }
        if (pos == std::string::npos) {
            break;
        }
        start = pos + 1;
    }

    return output;
}

static json model_entry_to_json(const yulie_model_entry & model) {
    return json{
        {"id", model.id},
        {"name", model.name},
        {"path", model.path},
    };
}

static yulie_model_entry model_entry_from_json(const json & item) {
    yulie_model_entry model;
    model.id = item.value("id", "");
    model.name = item.value("name", "");
    model.path = item.value("path", "");
    return model;
}

static yulie_config load_yulie_config(const fs::path & config_path) {
    yulie_config config;

    std::ifstream file(config_path);
    if (!file) {
        return config;
    }

    try {
        json data = json::parse(file);
        config.version = data.value("version", YULIE_CONFIG_VERSION);
        config.active_model = data.value("active_model", "");
        config.system_prompt = data.value("system_prompt", YULIE_DEFAULT_SYSTEM_PROMPT);

        if (data.contains("scan_paths") && data["scan_paths"].is_array()) {
            for (const auto & item : data["scan_paths"]) {
                if (item.is_string()) {
                    config.scan_paths.push_back(item.get<std::string>());
                }
            }
        }

        if (data.contains("models") && data["models"].is_array()) {
            for (const auto & item : data["models"]) {
                if (item.is_object()) {
                    config.models.push_back(model_entry_from_json(item));
                }
            }
        }
    } catch (const std::exception & err) {
        fprintf(stderr, "warning: failed to parse %s: %s\n", config_path.string().c_str(), err.what());
    }

    return config;
}

static void ensure_config_defaults(yulie_config & config, const fs::path & home_dir) {
    if (config.version <= 0) {
        config.version = YULIE_CONFIG_VERSION;
    }

    if (config.system_prompt.empty()) {
        config.system_prompt = YULIE_DEFAULT_SYSTEM_PROMPT;
    }

    if (config.scan_paths.empty()) {
        config.scan_paths.push_back((home_dir / "models").string());
    }
}

static bool save_yulie_config(const fs::path & config_path, const yulie_config & config) {
    std::error_code ec;
    fs::create_directories(config_path.parent_path(), ec);

    std::ofstream file(config_path);
    if (!file) {
        return false;
    }

    json data = {
        {"version", config.version},
        {"active_model", config.active_model},
        {"system_prompt", config.system_prompt},
        {"scan_paths", config.scan_paths},
        {"models", json::array()},
    };

    for (const auto & model : config.models) {
        data["models"].push_back(model_entry_to_json(model));
    }

    file << data.dump(2) << '\n';
    return file.good();
}

static std::string ensure_unique_model_id(const std::string & desired, const std::set<std::string> & used_ids) {
    std::string candidate = desired.empty() ? "model" : desired;
    if (used_ids.find(candidate) == used_ids.end()) {
        return candidate;
    }

    int suffix = 2;
    while (true) {
        std::string numbered = candidate + "-" + std::to_string(suffix);
        if (used_ids.find(numbered) == used_ids.end()) {
            return numbered;
        }
        ++suffix;
    }
}

static std::string suggested_model_id(const std::string & model_path) {
    return slugify(fs::path(model_path).stem().string());
}

static void set_model_completion_tokens(const std::vector<yulie_model_entry> & models) {
    std::set<std::string> deduped;
    g_model_completion_tokens.clear();

    for (const auto & model : models) {
        if (!model.id.empty() && deduped.insert(model.id).second) {
            g_model_completion_tokens.push_back(model.id);
        }

        const std::string filename = fs::path(model.path).filename().string();
        if (!filename.empty() && deduped.insert(filename).second) {
            g_model_completion_tokens.push_back(filename);
        }
    }
}

static bool has_model_source_env() {
    return !get_env_or_empty("LLAMA_ARG_MODEL").empty() ||
           !get_env_or_empty("LLAMA_ARG_MODEL_URL").empty() ||
           !get_env_or_empty("LLAMA_ARG_HF_REPO").empty() ||
           !get_env_or_empty("LLAMA_ARG_DOCKER_REPO").empty();
}

static bool has_explicit_model_source_in_argv(int argc, char ** argv) {
    const std::set<std::string> flags = {
        "-m", "--model",
        "-mu", "--model-url",
        "-dr", "--docker-repo",
        "-hf", "-hfr", "--hf-repo",
    };

    for (int i = 1; i < argc; ++i) {
        if (flags.find(argv[i]) != flags.end()) {
            return true;
        }
    }

    return has_model_source_env();
}

static std::vector<std::string> build_parse_args(int argc, char ** argv, bool inject_model_placeholder) {
    std::vector<std::string> args;
    args.reserve(static_cast<size_t>(argc) + 2);

    for (int i = 0; i < argc; ++i) {
        args.emplace_back(argv[i]);
    }

    if (inject_model_placeholder) {
        args.emplace_back("--model");
        args.emplace_back(YULIE_AUTODETECT_SENTINEL);
    }

    return args;
}

static std::vector<char *> build_argv_ptrs(std::vector<std::string> & args) {
    std::vector<char *> argv;
    argv.reserve(args.size());
    for (auto & arg : args) {
        argv.push_back(arg.data());
    }
    return argv;
}

struct cli_context {
    server_context ctx_server;
    json messages = json::array();
    std::vector<raw_buffer> input_files;
    task_params defaults;
    bool verbose_prompt;
    int reasoning_budget = -1;
    std::string reasoning_budget_message;

    cli_context(const common_params & params) {
        defaults.sampling    = params.sampling;
        defaults.speculative = params.speculative;
        defaults.n_keep      = params.n_keep;
        defaults.n_predict   = params.n_predict;
        defaults.antiprompt  = params.antiprompt;

        defaults.stream = true;
        defaults.timings_per_token = true;

        verbose_prompt = params.verbose_prompt;
        reasoning_budget = params.reasoning_budget;
        reasoning_budget_message = params.reasoning_budget_message;
    }

    std::string generate_completion(result_timings & out_timings) {
        server_response_reader rd = ctx_server.get_response_reader();
        auto chat_params = format_chat();
        {
            server_task task = server_task(SERVER_TASK_TYPE_COMPLETION);
            task.id         = rd.get_new_id();
            task.index      = 0;
            task.params     = defaults;
            task.cli_prompt = chat_params.prompt;
            task.cli_files  = input_files;
            task.cli        = true;

            task.params.chat_parser_params = common_chat_parser_params(chat_params);
            task.params.chat_parser_params.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
            if (!chat_params.parser.empty()) {
                task.params.chat_parser_params.parser.load(chat_params.parser);
            }

            if (!chat_params.thinking_end_tag.empty()) {
                const llama_vocab * vocab = llama_model_get_vocab(
                    llama_get_model(ctx_server.get_llama_context()));

                task.params.sampling.reasoning_budget_tokens = reasoning_budget;
                task.params.sampling.generation_prompt = chat_params.generation_prompt;

                if (!chat_params.thinking_start_tag.empty()) {
                    task.params.sampling.reasoning_budget_start =
                        common_tokenize(vocab, chat_params.thinking_start_tag, false, true);
                }
                task.params.sampling.reasoning_budget_end =
                    common_tokenize(vocab, chat_params.thinking_end_tag, false, true);
                task.params.sampling.reasoning_budget_forced =
                    common_tokenize(vocab, reasoning_budget_message + chat_params.thinking_end_tag, false, true);
            }

            rd.post_task({std::move(task)});
        }

        if (verbose_prompt) {
            console::set_display(DISPLAY_TYPE_PROMPT);
            console::log("%s\n\n", chat_params.prompt.c_str());
            console::set_display(DISPLAY_TYPE_RESET);
        }

        console::spinner::start();
        server_task_result_ptr result = rd.next(should_stop);

        console::spinner::stop();
        std::string curr_content;
        bool is_thinking = false;

        while (result) {
            if (should_stop()) {
                break;
            }
            if (result->is_error()) {
                json err_data = result->to_json();
                if (err_data.contains("message")) {
                    console::error("Error: %s\n", err_data["message"].get<std::string>().c_str());
                } else {
                    console::error("Error: %s\n", err_data.dump().c_str());
                }
                return curr_content;
            }
            auto res_partial = dynamic_cast<server_task_result_cmpl_partial *>(result.get());
            if (res_partial) {
                out_timings = std::move(res_partial->timings);
                for (const auto & diff : res_partial->oaicompat_msg_diffs) {
                    if (!diff.content_delta.empty()) {
                        if (is_thinking) {
                            console::log("\n[End thinking]\n\n");
                            console::set_display(DISPLAY_TYPE_RESET);
                            is_thinking = false;
                        }
                        curr_content += diff.content_delta;
                        console::log("%s", diff.content_delta.c_str());
                        console::flush();
                    }
                    if (!diff.reasoning_content_delta.empty()) {
                        console::set_display(DISPLAY_TYPE_REASONING);
                        if (!is_thinking) {
                            console::log("[Start thinking]\n");
                        }
                        is_thinking = true;
                        console::log("%s", diff.reasoning_content_delta.c_str());
                        console::flush();
                    }
                }
            }
            auto res_final = dynamic_cast<server_task_result_cmpl_final *>(result.get());
            if (res_final) {
                out_timings = std::move(res_final->timings);
                break;
            }
            result = rd.next(should_stop);
        }
        g_is_interrupted.store(false);
        return curr_content;
    }

    std::string load_input_file(const std::string & fname, bool is_media) {
        std::ifstream file(fname, std::ios::binary);
        if (!file) {
            return "";
        }
        if (is_media) {
            raw_buffer buf;
            buf.assign((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            input_files.push_back(std::move(buf));
            return mtmd_default_marker();
        }

        return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    }

    common_chat_params format_chat() {
        auto meta = ctx_server.get_meta();
        auto & chat_params = meta.chat_params;

        common_chat_templates_inputs inputs;
        inputs.messages              = common_chat_msgs_parse_oaicompat(messages);
        inputs.tools                 = {};
        inputs.tool_choice           = COMMON_CHAT_TOOL_CHOICE_NONE;
        inputs.json_schema           = "";
        inputs.grammar               = "";
        inputs.use_jinja             = chat_params.use_jinja;
        inputs.parallel_tool_calls   = false;
        inputs.add_generation_prompt = true;
        inputs.reasoning_format      = COMMON_REASONING_FORMAT_DEEPSEEK;
        inputs.force_pure_content    = chat_params.force_pure_content;
        inputs.enable_thinking       = chat_params.enable_thinking ? common_chat_templates_support_enable_thinking(chat_params.tmpls.get()) : false;

        return common_chat_templates_apply(chat_params.tmpls.get(), inputs);
    }
};

struct yulie_app {
    fs::path home_dir = get_yulie_home_dir();
    fs::path config_path = home_dir / "config.json";
    yulie_config config = load_yulie_config(config_path);

    common_params template_params;
    common_params active_params;
    std::optional<yulie_model_entry> active_local_model;

    std::unique_ptr<cli_context> ctx_cli;
    std::unique_ptr<std::thread> inference_thread;

    explicit yulie_app(const common_params & params) :
        template_params(params),
        active_params(params) {
        ensure_config_defaults(config, home_dir);

        template_params.prompt.clear();
        template_params.image.clear();

        if (template_params.system_prompt.empty()) {
            template_params.system_prompt = config.system_prompt;
        }
        if (active_params.system_prompt.empty()) {
            active_params.system_prompt = template_params.system_prompt;
        }
    }

    std::vector<fs::path> get_scan_roots() const {
        std::vector<fs::path> roots;
        std::set<std::string> seen;

        auto add_root = [&](const fs::path & root) {
            if (root.empty()) {
                return;
            }

            std::string normalized = normalize_path(root.string());
            if (normalized.empty()) {
                return;
            }
            if (seen.find(path_compare_key(normalized)) != seen.end()) {
                return;
            }
            seen.insert(path_compare_key(normalized));
            roots.emplace_back(normalized);
        };

        add_root(home_dir / "models");

        for (const auto & item : config.scan_paths) {
            add_root(expand_user_path(item));
        }

        for (const auto & item : split_env_paths(get_env_or_empty("YULIE_MODEL_DIR"))) {
            add_root(expand_user_path(item));
        }

        const fs::path executable_dir = get_executable_path().parent_path();
        add_root(executable_dir / "models");
        add_root(executable_dir.parent_path() / "models");
        add_root(executable_dir.parent_path().parent_path() / "models");
        add_root(fs::current_path() / "models");
        add_root(fs::current_path() / "gguf");

        return roots;
    }

    std::vector<yulie_model_entry> collect_models() const {
        std::vector<yulie_model_entry> models;
        std::set<std::string> seen_paths;
        std::set<std::string> used_ids;

        auto add_model = [&](yulie_model_entry model) {
            model.path = normalize_path(model.path);
            if (model.path.empty() || !is_usable_model_file(fs::path(model.path))) {
                return;
            }

            const std::string path_key = path_compare_key(model.path);
            if (seen_paths.find(path_key) != seen_paths.end()) {
                return;
            }

            if (model.name.empty()) {
                model.name = display_name_from_path(model.path);
            }
            model.id = ensure_unique_model_id(model.id.empty() ? suggested_model_id(model.path) : slugify(model.id), used_ids);

            seen_paths.insert(path_key);
            used_ids.insert(model.id);
            models.push_back(std::move(model));
        };

        for (const auto & model : config.models) {
            add_model(model);
        }

        for (const auto & root : get_scan_roots()) {
            std::error_code ec;
            if (!fs::exists(root, ec) || ec) {
                continue;
            }

            fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec);
            fs::recursive_directory_iterator end;
            for (; it != end; it.increment(ec)) {
                if (ec) {
                    ec.clear();
                    continue;
                }

                if (it.depth() > YULIE_MODEL_SCAN_DEPTH) {
                    it.disable_recursion_pending();
                    continue;
                }

                if (!it->is_regular_file(ec)) {
                    ec.clear();
                    continue;
                }

                add_model({
                    "",
                    display_name_from_path(it->path().string()),
                    it->path().string(),
                });
            }
        }

        std::sort(models.begin(), models.end(), [](const auto & lhs, const auto & rhs) {
            const std::string lhs_name = to_lower_ascii(lhs.name);
            const std::string rhs_name = to_lower_ascii(rhs.name);
            if (lhs_name == rhs_name) {
                return lhs.path < rhs.path;
            }
            return lhs_name < rhs_name;
        });

        return models;
    }

    yulie_model_entry upsert_model(yulie_model_entry model, bool make_active) {
        model.path = normalize_path(model.path);
        if (model.name.empty()) {
            model.name = display_name_from_path(model.path);
        }

        std::set<std::string> used_ids;
        size_t existing_index = config.models.size();
        const std::string model_path_key = path_compare_key(model.path);

        for (size_t i = 0; i < config.models.size(); ++i) {
            const auto & existing = config.models[i];
            if (path_compare_key(normalize_path(existing.path)) == model_path_key) {
                existing_index = i;
                continue;
            }
            if (!existing.id.empty()) {
                used_ids.insert(existing.id);
            }
        }

        std::string desired_id = model.id.empty() ? suggested_model_id(model.path) : slugify(model.id);
        model.id = ensure_unique_model_id(desired_id, used_ids);

        if (existing_index < config.models.size()) {
            config.models[existing_index] = model;
        } else {
            config.models.push_back(model);
        }

        if (make_active) {
            config.active_model = model.id;
        }

        save_yulie_config(config_path, config);
        set_model_completion_tokens(collect_models());
        return model;
    }

    std::optional<yulie_model_entry> resolve_model_reference(const std::string & value, const std::vector<yulie_model_entry> & models) const {
        const std::string query = string_strip(value);
        if (query.empty()) {
            return std::nullopt;
        }

        bool is_number = !query.empty() && std::all_of(query.begin(), query.end(), [](unsigned char ch) {
            return std::isdigit(ch);
        });
        if (is_number) {
            const size_t index = static_cast<size_t>(std::stoul(query));
            if (index >= 1 && index <= models.size()) {
                return models[index - 1];
            }
        }

        const std::string normalized_path = normalize_path(query);
        if (!normalized_path.empty() && is_usable_model_file(fs::path(normalized_path))) {
            for (const auto & model : models) {
                if (path_compare_key(model.path) == path_compare_key(normalized_path)) {
                    return model;
                }
            }
            return yulie_model_entry{
                suggested_model_id(normalized_path),
                display_name_from_path(normalized_path),
                normalized_path,
            };
        }

        const std::string query_lower = to_lower_ascii(query);
        for (const auto & model : models) {
            if (to_lower_ascii(model.id) == query_lower ||
                to_lower_ascii(model.name) == query_lower ||
                to_lower_ascii(fs::path(model.path).filename().string()) == query_lower) {
                return model;
            }
        }

        return std::nullopt;
    }

    static std::optional<size_t> prompt_for_model_choice(const std::vector<yulie_model_entry> & models) {
        console::set_display(DISPLAY_TYPE_USER_INPUT);
        console::log("Select model number and press Enter: ");
        std::string line;
        console::readline(line, false);
        console::set_display(DISPLAY_TYPE_RESET);
        console::log("\n");

        line = string_strip(line);
        if (line.empty()) {
            return std::nullopt;
        }

        bool is_number = std::all_of(line.begin(), line.end(), [](unsigned char ch) {
            return std::isdigit(ch);
        });
        if (!is_number) {
            return std::nullopt;
        }

        const size_t index = static_cast<size_t>(std::stoul(line));
        if (index < 1 || index > models.size()) {
            return std::nullopt;
        }

        return index - 1;
    }

    void print_model_list() const {
        const auto models = collect_models();
        if (models.empty()) {
            console::log("No local GGUF models found.\n");
            return;
        }

        console::log("Available local models:\n");
        for (size_t i = 0; i < models.size(); ++i) {
            const bool is_active = active_local_model.has_value() &&
                path_compare_key(models[i].path) == path_compare_key(active_local_model->path);
            console::log("  %zu. %s%s\n", i + 1, models[i].name.c_str(), is_active ? " [active]" : "");
            console::log("     id   : %s\n", models[i].id.c_str());
            console::log("     path : %s\n", models[i].path.c_str());
        }
    }

    void print_no_model_help() const {
        console::error("No GGUF model is configured for Yulie CLI.\n");
        console::log("Put a model in one of these folders or start once with `yulie -m <path-to-model.gguf>`:\n");
        for (const auto & root : get_scan_roots()) {
            console::log("  %s\n", root.string().c_str());
        }
    }

    bool resolve_startup_model() {
        const bool has_remote_model =
            !active_params.model.hf_repo.empty() ||
            !active_params.model.url.empty() ||
            !active_params.model.docker_repo.empty();

        if (!active_params.model.path.empty()) {
            active_params.model.path = normalize_path(active_params.model.path);
            active_local_model = yulie_model_entry{
                suggested_model_id(active_params.model.path),
                display_name_from_path(active_params.model.path),
                active_params.model.path,
            };
            return true;
        }

        if (has_remote_model) {
            active_local_model.reset();
            return true;
        }

        const auto models = collect_models();
        set_model_completion_tokens(models);

        if (!config.active_model.empty()) {
            for (const auto & model : models) {
                if (model.id == config.active_model) {
                    active_params.model.path = model.path;
                    active_local_model = model;
                    return true;
                }
            }
        }

        if (models.empty()) {
            print_no_model_help();
            return false;
        }

        if (models.size() == 1) {
            active_params.model.path = models.front().path;
            active_local_model = models.front();
            console::log("Using detected default model: %s\n", models.front().name.c_str());
            return true;
        }

        console::log("Select a default local model for Yulie CLI:\n");
        print_model_list();
        const auto selected = prompt_for_model_choice(models);
        if (!selected.has_value()) {
            console::error("Model selection cancelled.\n");
            return false;
        }

        active_params.model.path = models[*selected].path;
        active_local_model = models[*selected];
        return true;
    }

    void seed_system_prompt() {
        if (!ctx_cli) {
            return;
        }

        ctx_cli->messages = json::array();
        ctx_cli->input_files.clear();

        if (!active_params.system_prompt.empty()) {
            ctx_cli->messages.push_back({
                {"role", "system"},
                {"content", active_params.system_prompt},
            });
        }
    }

    bool start_context(common_params params) {
        auto next_ctx = std::make_unique<cli_context>(params);

        console::log("\nLoading model... ");
        console::spinner::start();
        if (!next_ctx->ctx_server.load_model(params)) {
            console::spinner::stop();
            console::error("\nFailed to load the model\n");
            return false;
        }
        console::spinner::stop();
        console::log("\n");

        auto next_thread = std::make_unique<std::thread>([ctx = next_ctx.get()]() {
            ctx->ctx_server.start_loop();
        });

        ctx_cli = std::move(next_ctx);
        inference_thread = std::move(next_thread);
        active_params = std::move(params);
        seed_system_prompt();
        return true;
    }

    bool initialize() {
        if (!resolve_startup_model()) {
            return false;
        }

        if (!start_context(active_params)) {
            return false;
        }

        if (active_local_model.has_value()) {
            active_local_model = upsert_model(*active_local_model, true);
        }

        return true;
    }

    void stop_context(bool print_memory_breakdown) {
        if (!ctx_cli) {
            return;
        }

        ctx_cli->ctx_server.terminate();
        if (inference_thread && inference_thread->joinable()) {
            inference_thread->join();
        }

        if (print_memory_breakdown) {
            common_log_set_verbosity_thold(LOG_LEVEL_INFO);
            llama_memory_breakdown_print(ctx_cli->ctx_server.get_llama_context());
        }

        inference_thread.reset();
        ctx_cli.reset();
    }

    bool switch_model(const yulie_model_entry & next_model) {
        if (active_local_model.has_value() &&
            path_compare_key(active_local_model->path) == path_compare_key(next_model.path)) {
            console::log("Model already active: %s\n", next_model.name.c_str());
            return true;
        }

        const common_params previous_params = active_params;
        const auto previous_local_model = active_local_model;

        stop_context(false);

        common_params next_params = template_params;
        next_params.model = {};
        next_params.model.path = normalize_path(next_model.path);

        if (!start_context(next_params)) {
            console::error("Failed to load '%s'. Restoring previous model...\n", next_model.name.c_str());
            active_local_model = previous_local_model;
            if (!start_context(previous_params)) {
                console::error("Failed to restore the previous model. Exiting.\n");
                return false;
            }
            return false;
        }

        active_local_model = upsert_model(next_model, true);
        console::log("Switched to model: %s\n", active_local_model->name.c_str());
        return true;
    }

    void print_banner() const {
        const auto inf = ctx_cli->ctx_server.get_meta();
        std::string modalities = "text";
        if (inf.has_inp_image) {
            modalities += ", vision";
        }
        if (inf.has_inp_audio) {
            modalities += ", audio";
        }

        console::log("\n");
        console::log("%s\n", YULIE_ASCII_LOGO);
        console::log("product    : Yulie CLI\n");
        console::log("build      : %s\n", inf.build_info.c_str());
        console::log("model      : %s\n", inf.model_name.c_str());
        console::log("modalities : %s\n", modalities.c_str());
        console::log("config     : %s\n", config_path.string().c_str());
        if (active_local_model.has_value()) {
            console::log("model file : %s\n", active_local_model->path.c_str());
        }
        if (!active_params.system_prompt.empty()) {
            console::log("system     : custom prompt active\n");
        }
        console::log("\n");
    }

    void print_commands() const {
        const auto inf = ctx_cli->ctx_server.get_meta();
        console::log("available commands:\n");
        console::log("  /help               show command help\n");
        console::log("  /model              pick a local GGUF model\n");
        console::log("  /model <ref|path>   switch by index, id, filename, or path\n");
        console::log("  /models             list local GGUF models\n");
        console::log("  /doctor             show config and scan diagnostics\n");
        console::log("  /regen              regenerate the last response\n");
        console::log("  /clear              clear the chat history\n");
        console::log("  /read <file>        add a text file\n");
        console::log("  /glob <pattern>     add text files using globbing pattern\n");
        if (inf.has_inp_image) {
            console::log("  /image <file>       add an image file\n");
        }
        if (inf.has_inp_audio) {
            console::log("  /audio <file>       add an audio file\n");
        }
        console::log("  /exit or Ctrl+C     stop or exit\n");
        console::log("\n");
    }

    void print_doctor() const {
        console::log("Yulie CLI diagnostics:\n");
        console::log("  home       : %s\n", home_dir.string().c_str());
        console::log("  config     : %s\n", config_path.string().c_str());
        console::log("  executable : %s\n", get_executable_path().string().c_str());
        if (active_local_model.has_value()) {
            console::log("  active     : %s\n", active_local_model->path.c_str());
        } else if (!active_params.model.path.empty()) {
            console::log("  active     : %s\n", active_params.model.path.c_str());
        } else if (!active_params.model.hf_repo.empty()) {
            console::log("  active     : %s\n", active_params.model.hf_repo.c_str());
        } else {
            console::log("  active     : <none>\n");
        }

        console::log("  scan roots :\n");
        for (const auto & root : get_scan_roots()) {
            console::log("    - %s\n", root.string().c_str());
        }

        const auto models = collect_models();
        console::log("  detected   : %zu local model(s)\n", models.size());
    }
};

static const std::array<const std::string, 11> cmds = {
    "/audio ",
    "/clear",
    "/doctor",
    "/exit",
    "/glob ",
    "/help",
    "/image ",
    "/model ",
    "/models",
    "/read ",
    "/regen",
};

static void add_path_matches(
        std::vector<std::pair<std::string, size_t>> & matches,
        const std::string & cmd,
        std::string_view line,
        size_t cursor_byte_pos) {
    if (line.length() < cmd.length() || cursor_byte_pos < cmd.length()) {
        return;
    }

    const std::string path_prefix  = std::string(line.substr(cmd.length(), cursor_byte_pos - cmd.length()));
    const std::string path_postfix = std::string(line.substr(cursor_byte_pos));
    auto cur_dir = fs::current_path();
    std::string cur_dir_str = cur_dir.string();
    std::string expanded_prefix = path_prefix;

#if !defined(_WIN32)
    if (string_starts_with(path_prefix, "~")) {
        const char * home = std::getenv("HOME");
        if (home && home[0]) {
            expanded_prefix = std::string(home) + path_prefix.substr(1);
        }
    }
    if (string_starts_with(expanded_prefix, "/")) {
#else
    if (!expanded_prefix.empty() && std::isalpha(static_cast<unsigned char>(expanded_prefix[0])) && expanded_prefix.find(':') == 1) {
#endif
        cur_dir = fs::path(expanded_prefix).parent_path();
        cur_dir_str = "";
    } else if (!path_prefix.empty()) {
        cur_dir /= fs::path(path_prefix).parent_path();
    }

    std::error_code ec;
    for (const auto & entry : fs::directory_iterator(cur_dir, ec)) {
        if (ec) {
            break;
        }
        if (!entry.exists(ec)) {
            ec.clear();
            continue;
        }

        const std::string path_full = entry.path().string();
        std::string path_entry =
            !cur_dir_str.empty() && string_starts_with(path_full, cur_dir_str)
                ? path_full.substr(cur_dir_str.length() + 1)
                : path_full;

        if (entry.is_directory(ec)) {
            path_entry.push_back(fs::path::preferred_separator);
        }

        if (expanded_prefix.empty() || string_starts_with(path_entry, expanded_prefix)) {
            std::string updated_line = cmd + path_entry;
            matches.emplace_back(updated_line + path_postfix, updated_line.length());
        }

        if (ec) {
            ec.clear();
        }
    }

    if (matches.empty()) {
        std::string updated_line = cmd + path_prefix;
        matches.emplace_back(updated_line + path_postfix, updated_line.length());
    }
}

static std::vector<std::pair<std::string, size_t>> auto_completion_callback(std::string_view line, size_t cursor_byte_pos) {
    std::vector<std::pair<std::string, size_t>> matches;
    std::string cmd;

    if (line.length() > 1 && line[0] == '/' && !std::any_of(cmds.begin(), cmds.end(), [line](const std::string & prefix) {
        return string_starts_with(line, prefix);
    })) {
        auto it = cmds.begin();
        while ((it = std::find_if(it, cmds.end(), [line](const std::string & cmd_line) {
            return string_starts_with(cmd_line, line);
        })) != cmds.end()) {
            matches.emplace_back(*it, (*it).length());
            ++it;
        }
        return matches;
    }

    auto it = std::find_if(cmds.begin(), cmds.end(), [line](const std::string & prefix) {
        return prefix.back() == ' ' && string_starts_with(line, prefix);
    });
    if (it == cmds.end()) {
        return matches;
    }
    cmd = *it;

    if (cmd == "/model " && line.length() >= cmd.length() && cursor_byte_pos >= cmd.length()) {
        const std::string prefix = to_lower_ascii(std::string(line.substr(cmd.length(), cursor_byte_pos - cmd.length())));
        const std::string postfix = std::string(line.substr(cursor_byte_pos));

        for (const auto & token : g_model_completion_tokens) {
            if (string_starts_with(to_lower_ascii(token), prefix)) {
                std::string updated_line = cmd + token;
                matches.emplace_back(updated_line + postfix, updated_line.length());
            }
        }
    }

    if (cmd != "/glob ") {
        add_path_matches(matches, cmd, line, cursor_byte_pos);
    }

    std::sort(matches.begin(), matches.end(), [](const auto & lhs, const auto & rhs) {
        return lhs.first.compare(0, lhs.second, rhs.first, 0, rhs.second) < 0;
    });
    matches.erase(std::unique(matches.begin(), matches.end()), matches.end());
    return matches;
}

int main(int argc, char ** argv) {
    common_params params;
    params.verbosity = LOG_LEVEL_ERROR;

    common_init();

    const bool inject_model_placeholder = !has_explicit_model_source_in_argv(argc, argv);
    auto parse_args = build_parse_args(argc, argv, inject_model_placeholder);
    auto parse_argv = build_argv_ptrs(parse_args);

    if (!common_params_parse(static_cast<int>(parse_argv.size()), parse_argv.data(), params, LLAMA_EXAMPLE_CLI)) {
        return 1;
    }

    if (params.model.path == YULIE_AUTODETECT_SENTINEL &&
        params.model.hf_repo.empty() &&
        params.model.url.empty() &&
        params.model.docker_repo.empty()) {
        params.model.path.clear();
    }

    if (params.conversation_mode == COMMON_CONVERSATION_MODE_DISABLED) {
        console::error("--no-conversation is not supported by yulie\n");
        console::error("please use llama-completion if you need raw completion mode\n");
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    console::init(params.simple_io, params.use_color);
    atexit([]() { console::cleanup(); });

    console::set_display(DISPLAY_TYPE_RESET);
    console::set_completion_callback(auto_completion_callback);

#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__))
    struct sigaction sigint_action;
    sigint_action.sa_handler = signal_handler;
    sigemptyset(&sigint_action.sa_mask);
    sigint_action.sa_flags = 0;
    sigaction(SIGINT, &sigint_action, nullptr);
    sigaction(SIGTERM, &sigint_action, nullptr);
#elif defined(_WIN32)
    auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
        return (ctrl_type == CTRL_C_EVENT) ? (signal_handler(SIGINT), true) : false;
    };
    SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif

    yulie_app app(params);
    if (!app.initialize()) {
        return 1;
    }

    app.print_banner();
    app.print_commands();

    std::string cur_msg;

    auto add_text_file = [&](const std::string & fname) -> bool {
        std::string marker = app.ctx_cli->load_input_file(fname, false);
        if (marker.empty()) {
            console::error("file does not exist or cannot be opened: '%s'\n", fname.c_str());
            return false;
        }

        const auto inf = app.ctx_cli->ctx_server.get_meta();
        if (inf.fim_sep_token != LLAMA_TOKEN_NULL) {
            cur_msg += common_token_to_piece(app.ctx_cli->ctx_server.get_llama_context(), inf.fim_sep_token, true);
            cur_msg += fname;
            cur_msg.push_back('\n');
        } else {
            cur_msg += "--- File: ";
            cur_msg += fname;
            cur_msg += " ---\n";
        }
        cur_msg += marker;
        console::log("Loaded text from '%s'\n", fname.c_str());
        return true;
    };

    while (true) {
        std::string buffer;
        console::set_display(DISPLAY_TYPE_USER_INPUT);
        if (params.prompt.empty()) {
            console::log("\n> ");
            std::string line;
            bool another_line = true;
            do {
                another_line = console::readline(line, params.multiline_input);
                buffer += line;
            } while (another_line);
        } else {
            for (auto & fname : params.image) {
                std::string marker = app.ctx_cli->load_input_file(fname, true);
                if (marker.empty()) {
                    console::error("file does not exist or cannot be opened: '%s'\n", fname.c_str());
                    break;
                }
                console::log("Loaded media from '%s'\n", fname.c_str());
                cur_msg += marker;
            }

            buffer = params.prompt;
            if (buffer.size() > 500) {
                console::log("\n> %s ... (truncated)\n", buffer.substr(0, 500).c_str());
            } else {
                console::log("\n> %s\n", buffer.c_str());
            }
            params.prompt.clear();
        }
        console::set_display(DISPLAY_TYPE_RESET);
        console::log("\n");

        if (should_stop()) {
            g_is_interrupted.store(false);
            break;
        }

        if (!buffer.empty() && buffer.back() == '\n') {
            buffer.pop_back();
        }

        if (buffer.empty()) {
            continue;
        }

        bool add_user_msg = true;
        const auto inf = app.ctx_cli->ctx_server.get_meta();

        if (string_starts_with(buffer, "/exit")) {
            break;
        } else if (string_starts_with(buffer, "/help")) {
            app.print_commands();
            continue;
        } else if (string_starts_with(buffer, "/models")) {
            app.print_model_list();
            continue;
        } else if (string_starts_with(buffer, "/doctor")) {
            app.print_doctor();
            continue;
        } else if (string_starts_with(buffer, "/model")) {
            const auto models = app.collect_models();
            std::optional<yulie_model_entry> selected_model;
            const std::string arg = string_strip(buffer.substr(6));

            if (arg.empty()) {
                if (models.empty()) {
                    console::error("No local GGUF models found. Start with `yulie -m <path>` once or place a model in the scan folders.\n");
                    continue;
                }
                app.print_model_list();
                const auto choice = yulie_app::prompt_for_model_choice(models);
                if (!choice.has_value()) {
                    console::error("Model selection cancelled.\n");
                    continue;
                }
                selected_model = models[*choice];
            } else {
                selected_model = app.resolve_model_reference(arg, models);
                if (!selected_model.has_value()) {
                    console::error("Unknown model reference: '%s'\n", arg.c_str());
                    continue;
                }
            }

            if (!app.switch_model(*selected_model)) {
                return 1;
            }
            continue;
        } else if (string_starts_with(buffer, "/regen")) {
            if (app.ctx_cli->messages.size() >= 2) {
                size_t last_idx = app.ctx_cli->messages.size() - 1;
                app.ctx_cli->messages.erase(last_idx);
                add_user_msg = false;
            } else {
                console::error("No message to regenerate.\n");
                continue;
            }
        } else if (string_starts_with(buffer, "/clear")) {
            app.seed_system_prompt();
            console::log("Chat history cleared.\n");
            continue;
        } else if (
                (string_starts_with(buffer, "/image ") && inf.has_inp_image) ||
                (string_starts_with(buffer, "/audio ") && inf.has_inp_audio)) {
            std::string fname = string_strip(buffer.substr(7));
            std::string marker = app.ctx_cli->load_input_file(fname, true);
            if (marker.empty()) {
                console::error("file does not exist or cannot be opened: '%s'\n", fname.c_str());
                continue;
            }
            cur_msg += marker;
            console::log("Loaded media from '%s'\n", fname.c_str());
            continue;
        } else if (string_starts_with(buffer, "/read ")) {
            std::string fname = string_strip(buffer.substr(6));
            add_text_file(fname);
            continue;
        } else if (string_starts_with(buffer, "/glob ")) {
            std::error_code ec;
            size_t count = 0;
            auto curdir = fs::current_path();
            std::string pattern = string_strip(buffer.substr(6));
            fs::path rel_path;

            auto startglob = pattern.find_first_of("![*?");
            if (startglob != std::string::npos && startglob != 0) {
                auto endpath = pattern.substr(0, startglob).find_last_of('/');
                if (endpath != std::string::npos) {
                    std::string rel_pattern = pattern.substr(0, endpath);
#if !defined(_WIN32)
                    if (string_starts_with(rel_pattern, "~")) {
                        const char * home = std::getenv("HOME");
                        if (home && home[0]) {
                            rel_pattern = std::string(home) + rel_pattern.substr(1);
                        }
                    }
#endif
                    rel_path = rel_pattern;
                    pattern.erase(0, endpath + 1);
                    curdir /= rel_path;
                }
            }

            for (const auto & entry : fs::recursive_directory_iterator(curdir,
                    fs::directory_options::skip_permission_denied, ec)) {
                if (!entry.is_regular_file()) {
                    continue;
                }

                std::string rel = fs::relative(entry.path(), curdir, ec).string();
                if (ec) {
                    ec.clear();
                    continue;
                }
                std::replace(rel.begin(), rel.end(), '\\', '/');

                if (!glob_match(pattern, rel)) {
                    continue;
                }

                if (!add_text_file((rel_path / rel).string())) {
                    continue;
                }

                if (++count >= FILE_GLOB_MAX_RESULTS) {
                    console::error("Maximum number of globbed files allowed (%zu) reached.\n", FILE_GLOB_MAX_RESULTS);
                    break;
                }
            }
            continue;
        } else {
            cur_msg += buffer;
        }

        if (add_user_msg) {
            app.ctx_cli->messages.push_back({
                {"role", "user"},
                {"content", cur_msg}
            });
            cur_msg.clear();
        }

        result_timings timings;
        std::string assistant_content = app.ctx_cli->generate_completion(timings);
        app.ctx_cli->messages.push_back({
            {"role", "assistant"},
            {"content", assistant_content}
        });
        console::log("\n");

        if (params.show_timings) {
            console::set_display(DISPLAY_TYPE_INFO);
            console::log("\n");
            console::log("[ Prompt: %.1f t/s | Generation: %.1f t/s ]\n", timings.prompt_per_second, timings.predicted_per_second);
            console::set_display(DISPLAY_TYPE_RESET);
        }

        if (params.single_turn) {
            break;
        }
    }

    console::set_display(DISPLAY_TYPE_RESET);
    console::log("\nExiting...\n");
    app.stop_context(true);

    return 0;
}
