// CLI regression checks for TASK 008 (INF-01/INF-02):
// - --load requires an explicit model path
// - --load requires a non-empty prompt (literal empty / missing / dangling --prompt)
// Positive controls: valid --load with prompt exits 0.
// Inference engine, checkpoint format, and training path are not modified.
#define main gpt_cli_main
#include "../src/gpt.cpp"
#undef main

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <io.h>
#include <fcntl.h>

namespace fs = std::filesystem;

static bool write_text(const fs::path& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(s.data(), (std::streamsize)s.size());
    return f.good();
}

struct RunResult { int code = -1; std::string out; };

static RunResult run_cli_capture(std::initializer_list<const char*> args) {
    RunResult rr;
    const fs::path tmp = fs::temp_directory_path() / "shade_cli_cap.txt";
    std::error_code ec; fs::remove(tmp, ec);
    int fd = _open(tmp.string().c_str(), _O_CREAT | _O_TRUNC | _O_WRONLY | _O_BINARY, 0600);
    if (fd < 0) { rr.code = -999; rr.out = "open-failed"; return rr; }
    int oldOut = _dup(1);
    int oldErr = _dup(2);
    _dup2(fd, 1);
    _dup2(fd, 2);
    std::vector<char*> av;
    for (const char* a : args) av.push_back(const_cast<char*>(a));
    rr.code = gpt_cli_main((int)av.size(), av.data());
    fflush(stdout); fflush(stderr);
    _dup2(oldOut, 1);
    _dup2(oldErr, 2);
    _close(oldOut); _close(oldErr); _close(fd);
    std::ifstream in(tmp, std::ios::binary);
    rr.out.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    fs::remove(tmp, ec);
    return rr;
}

int main() {
    int fails = 0;
    auto expect = [&](bool cond, const char* name) {
        if (cond) printf("PASS %s\n", name);
        else { printf("FAIL %s\n", name); fails++; }
    };

    const fs::path dir = fs::temp_directory_path() / "shade_gpt_infer_cli_checks";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);

    // Build a minimal valid checkpoint so positive --load cases exercise the
    // real inference path without training.
    const fs::path model = dir / "model.bin";
    Tokenizer tok;
    tok.build("hello world hello shade\n", 64);
    GPTConfig cfg{};
    cfg.vocab = tok.vocab_size;
    cfg.dim = 8;
    cfg.blocks = 1;
    cfg.max_len = 4;
    GPT g(cfg.vocab, cfg.dim, cfg.blocks, cfg.max_len);
    expect(save_gpt(model.string(), g, tok), "fixture: minimal checkpoint saved");
    expect(fs::exists(model), "fixture: checkpoint exists");

    auto cli = [&](std::initializer_list<const char*> args) {
        std::vector<char*> av;
        for (const char* a : args) av.push_back(const_cast<char*>(a));
        return gpt_cli_main((int)av.size(), av.data());
    };

    // ---- Positive controls ----
    expect(cli({ "shade", "--load", model.string().c_str(), "hello" }) == 0,
           "positive: --load <model> <prompt> exits 0");
    expect(cli({ "shade", "--load", model.string().c_str(), "--prompt", "hello" }) == 0,
           "positive: --load <model> --prompt <prompt> exits 0");

    // ---- INF-01: missing / empty / dangling prompt ----
    expect(cli({ "shade", "--load", model.string().c_str() }) == 1,
           "INF-01: --load without prompt exits 1");
    expect(cli({ "shade", "--load", model.string().c_str(), "--prompt" }) == 1,
           "INF-01: dangling --prompt exits 1");
    expect(cli({ "shade", "--load", model.string().c_str(), "--prompt", "" }) == 1,
           "INF-01: empty --prompt value exits 1");

    // ---- INF-02: missing model path ----
    expect(cli({ "shade", "--load" }) == 1,
           "INF-02: --load without model path exits 1");
    expect(cli({ "shade", "--load", "--prompt", "hello" }) == 1,
           "INF-02: --load --prompt hi (no model path) exits 1");
    expect(cli({ "shade", "--load", "" }) == 1,
           "INF-02: empty --load path exits 1 (8th case)");

    // ---- Follow-up fixes (P3, TASK 008 scope extension approved by agent decision) ----
    // OBS-02: explicit --prompt "" must not fall back to positional arg.
    expect(cli({ "shade", "--load", model.string().c_str(), "--prompt", "", "hello" }) == 1,
           "OBS-02 fixed: --prompt \"\" hello does not use positional fallback");
    // OBS-03: known flag after --prompt is not consumed as prompt text.
    expect(cli({ "shade", "--load", model.string().c_str(), "--prompt", "--data" }) == 1,
           "OBS-03 fixed: --prompt --data is rejected (not consumed as prompt)");
    // OBS-04: repeated --load without a valid path invalidates previous path.
    expect(cli({ "shade", "--load", model.string().c_str(), "hello", "--load" }) == 1,
           "OBS-04 fixed: repeated --load without path is rejected");

    // ---- TASK 009 (CLI audit/hardening) ----
    // CLI-04: unknown flag-like token after --prompt (space form) must not be consumed.
    expect(cli({ "shade", "--load", model.string().c_str(), "--prompt", "--unknown" }) == 1,
           "CLI-04: --prompt --unknown is rejected");
    expect(cli({ "shade", "--load", model.string().c_str(), "--prompt", "-x" }) == 1,
           "CLI-04: --prompt -x is rejected");

    // CLI-05: duplicate options rejected.
    expect(cli({ "shade", "--load", model.string().c_str(), "--load", model.string().c_str(), "hello" }) == 1,
           "CLI-05: duplicate --load rejected");
    expect(cli({ "shade", "--load", model.string().c_str(), "--prompt", "hello", "--prompt", "world" }) == 1,
           "CLI-05: duplicate --prompt rejected");
    expect(cli({ "shade", "--load", model.string().c_str(), "--data", "a.txt", "--data", "b.txt", "hello" }) == 1,
           "CLI-05: duplicate --data rejected");
    expect(cli({ "shade", "--load", model.string().c_str(), "--model", "a.bin", "--model", "b.bin", "hello" }) == 1,
           "CLI-05: duplicate --model rejected");

    // CLI-06: dangling --data/--model rejected.
    expect(cli({ "shade", "--load", model.string().c_str(), "--data" }) == 1,
           "CLI-06: dangling --data rejected");
    expect(cli({ "shade", "--load", model.string().c_str(), "--model" }) == 1,
           "CLI-06: dangling --model rejected");
    expect(cli({ "shade", "--load", model.string().c_str(), "--data", "--prompt", "hello" }) == 1,
           "CLI-06: --data followed by flag rejected");

    // CLI-07: whitespace-only prompt rejected.
    expect(cli({ "shade", "--load", model.string().c_str(), "--prompt", "   " }) == 1,
           "CLI-07: whitespace-only --prompt rejected");
    expect(cli({ "shade", "--load", model.string().c_str(), "   " }) == 1,
           "CLI-07: whitespace-only positional prompt rejected");

    // CLI-08: literal prompt equal to known flag via --prompt= form.
    expect(cli({ "shade", "--load", model.string().c_str(), "--prompt=--data" }) == 0,
           "CLI-08: --prompt=--data accepted as literal prompt");
    expect(cli({ "shade", "--load", model.string().c_str(), "--prompt=--unknown" }) == 0,
           "CLI-08: --prompt=--unknown accepted as literal prompt");
    // Equals form also works for load path.
    expect(cli({ "shade", std::string("--load=" + model.string()).c_str(), "hello" }) == 0,
           "CLI-08/control: --load=<path> works");

    // ---- Extra audit cases requested by reviewer ----
    expect(cli({ "shade", "--load", model.string().c_str(), "--prompt=" }) == 1,
           "AUDIT: --prompt= (empty) rejected");
    expect(cli({ "shade", "--load=" }) == 1,
           "AUDIT: --load= (empty) rejected");
    expect(cli({ "shade", "--load", model.string().c_str(), "--prompt=hello world" }) == 0,
           "AUDIT: --prompt=hello world preserves spaces");
    expect(cli({ "shade", "--prompt=hello", "--load", model.string().c_str() }) == 0,
           "AUDIT: --prompt= before --load works");
    expect(cli({ "shade", "--load", model.string().c_str(), "--prompt=hello", "world" }) == 1,
           "AUDIT: positional arg after explicit --prompt is rejected as unknown/extra");
    expect(cli({ "shade", "--load", model.string().c_str(), "--prompt==hello" }) == 0,
           "AUDIT: --prompt==hello treated as literal '=hello'");
    expect(cli({ "shade", "--load", model.string().c_str(), "--data=--unknown", "--prompt", "hello" }) == 0,
           "AUDIT: --data=--unknown accepted as literal value (equals form)");
    expect(cli({ "shade", "--load", model.string().c_str(), "--data", "--unknown", "--prompt", "hello" }) == 1,
           "AUDIT: --data --unknown (space form, flag-like) rejected");
    // --model=--unknown is accepted by parser as literal value (equals form), but it overrides model_path
    // and inference then fails to load that path. This is a semantic footgun (P3): parse ok, runtime fail.
    expect(cli({ "shade", "--load", model.string().c_str(), "--model=--unknown", "--prompt", "hello" }) == 1,
           "AUDIT: --model=--unknown parse-accepted as literal but load fails (semantic footgun, P3)");
    expect(cli({ "shade", "--load", model.string().c_str(), "--prompt", "hello\tworld" }) == 0,
           "AUDIT: prompt containing tab is accepted (not whitespace-only)");
    expect(cli({ "shade", "--load", model.string().c_str(), "--prompt", "\t  \t" }) == 1,
           "AUDIT: tab/space-only prompt rejected");

    // ---- Message-text assertions (reviewer-requested) ----
    {
        auto r = run_cli_capture({"shade", "--load"});
        expect(r.code == 1 && r.out.find("ERROR: --load requires a model path") != std::string::npos,
               "MSG: missing --load value message");
    }
    {
        auto r = run_cli_capture({"shade", "--load="});
        expect(r.code == 1 && r.out.find("ERROR: --load requires a model path") != std::string::npos,
               "MSG: empty --load= message");
    }
    {
        auto r = run_cli_capture({"shade", "--load", model.string().c_str(), "--load", model.string().c_str(), "hello"});
        expect(r.code == 1 && r.out.find("ERROR: duplicate --load") != std::string::npos,
               "MSG: duplicate --load message");
    }
    {
        auto r = run_cli_capture({"shade", "--load", model.string().c_str(), "--prompt", "hello", "--prompt", "world"});
        expect(r.code == 1 && r.out.find("ERROR: duplicate --prompt") != std::string::npos,
               "MSG: duplicate --prompt message");
    }
    {
        auto r = run_cli_capture({"shade", "--load", model.string().c_str(), "--data"});
        expect(r.code == 1 && r.out.find("ERROR: --data requires a value") != std::string::npos,
               "MSG: dangling --data message");
    }
    {
        auto r = run_cli_capture({"shade", "--load", model.string().c_str(), "--model"});
        expect(r.code == 1 && r.out.find("ERROR: --model requires a value") != std::string::npos,
               "MSG: dangling --model message");
    }
    {
        auto r = run_cli_capture({"shade", "--load", model.string().c_str(), "--data", "a.txt", "--data", "b.txt", "hello"});
        expect(r.code == 1 && r.out.find("ERROR: duplicate --data") != std::string::npos,
               "MSG: duplicate --data message");
    }
    {
        auto r = run_cli_capture({"shade", "--load", model.string().c_str(), "--model", "a.bin", "--model", "b.bin", "hello"});
        expect(r.code == 1 && r.out.find("ERROR: duplicate --model") != std::string::npos,
               "MSG: duplicate --model message");
    }
    {
        auto r = run_cli_capture({"shade", "--load", model.string().c_str(), "--prompt="});
        expect(r.code == 1 && r.out.find("ERROR: --prompt requires a non-empty prompt") != std::string::npos,
               "MSG: empty --prompt= message");
    }
    {
        auto r = run_cli_capture({"shade", "--load", model.string().c_str()});
        expect(r.code == 1 && r.out.find("ERROR: --prompt requires a non-empty prompt") != std::string::npos,
               "MSG: --load without prompt message");
    }
    {
        auto r = run_cli_capture({"shade", "--load", model.string().c_str(), "--data="});
        expect(r.code == 1 && r.out.find("ERROR: --data requires a value") != std::string::npos,
               "MSG: empty --data= message");
    }
    {
        auto r = run_cli_capture({"shade", "--load", model.string().c_str(), "--model="});
        expect(r.code == 1 && r.out.find("ERROR: --model requires a value") != std::string::npos,
               "MSG: empty --model= message");
    }
    {
        auto r = run_cli_capture({"shade", "--train", "--data=__no_such_data__.txt", "--model=__no_such_model__.bin"});
        expect(r.code == 1 && r.out.find("ERROR: can't open __no_such_data__.txt") != std::string::npos,
               "MSG: --data= train-mode passes parsed path");
    }
    {
        auto r = run_cli_capture({"shade", "--train", "--data", "__no_such_data2__.txt", "--model=__no_such_model2__.bin"});
        expect(r.code == 1 && r.out.find("ERROR: can't open __no_such_data2__.txt") != std::string::npos,
               "MSG: mixed --data space + --model= train-mode passes parsed path");
    }
    // AUDIT: --model= must be actually used by train mode (not only --data= dispatch).
    {
        const fs::path ds = dir / "tiny_train.txt";
        const fs::path model_out = dir / "model_from_eq.bin";
        // Default train config uses ctx=32, so dataset must provide >= 34 tokens.
        std::string data;
        for (int i = 0; i < 40; ++i) data += "a b c d e f g h ";
        expect(write_text(ds, data), "fixture: tiny train dataset written");
        std::error_code ec; fs::remove(model_out, ec);
        auto r = run_cli_capture({"shade", "--train",
                                  (std::string("--data=") + ds.string()).c_str(),
                                  (std::string("--model=") + model_out.string()).c_str()});
        expect(r.code == 0, "AUDIT: --train with --data= and --model= exits 0");
        expect(fs::exists(model_out), "AUDIT: --model= path was used (checkpoint created)");
    }

    // ---- TASK 013 / T4-04: --epochs parsing/validation/dispatch ----
    {
        auto r = run_cli_capture({"shade", "--train", "--epochs"});
        expect(r.code == 1 && r.out.find("ERROR: --epochs requires a value") != std::string::npos,
               "T4-04: --epochs missing value rejected");
    }
    {
        auto r = run_cli_capture({"shade", "--train", "--epochs="});
        expect(r.code == 1 && r.out.find("ERROR: --epochs requires a value") != std::string::npos,
               "T4-04: --epochs= empty rejected");
    }
    {
        auto r = run_cli_capture({"shade", "--train", "--epochs", "0"});
        expect(r.code == 1 && r.out.find("ERROR: --epochs must be an integer in [1, 2147483647]") != std::string::npos,
               "T4-04: --epochs 0 rejected");
    }
    {
        auto r = run_cli_capture({"shade", "--train", "--epochs", "-1"});
        expect(r.code == 1 && r.out.find("ERROR: --epochs requires a value") != std::string::npos,
               "T4-04: --epochs -1 (flag-like space form) rejected");
    }
    {
        auto r = run_cli_capture({"shade", "--train", "--epochs=-1"});
        expect(r.code == 1 && r.out.find("ERROR: --epochs must be an integer in [1, 2147483647]") != std::string::npos,
               "T4-04: --epochs=-1 rejected");
    }
    {
        auto r = run_cli_capture({"shade", "--train", "--epochs", "abc"});
        expect(r.code == 1 && r.out.find("ERROR: --epochs must be an integer in [1, 2147483647]") != std::string::npos,
               "T4-04: --epochs abc rejected");
    }
    {
        auto r = run_cli_capture({"shade", "--train", "--epochs", "1.5"});
        expect(r.code == 1 && r.out.find("ERROR: --epochs must be an integer in [1, 2147483647]") != std::string::npos,
               "T4-04: --epochs 1.5 rejected");
    }
    {
        auto r = run_cli_capture({"shade", "--train", "--epochs", "99999999999999999999"});
        expect(r.code == 1 && r.out.find("ERROR: --epochs must be an integer in [1, 2147483647]") != std::string::npos,
               "T4-04: --epochs overflow rejected");
    }
    {
        auto r = run_cli_capture({"shade", "--train", "--epochs", "1", "--epochs", "2"});
        expect(r.code == 1 && r.out.find("ERROR: duplicate --epochs") != std::string::npos,
               "T4-04: duplicate --epochs rejected");
    }
    {
        auto r = run_cli_capture({"shade", "--train", "--epochs", "--data"});
        expect(r.code == 1 && r.out.find("ERROR: --epochs requires a value") != std::string::npos,
               "T4-04: --epochs followed by flag rejected");
    }
    {
        auto r = run_cli_capture({"shade", "--load", model.string().c_str(), "--prompt", "hello", "--epochs", "100"});
        expect(r.code == 1 && r.out.find("ERROR: --epochs can only be used with --train or --resume/--continue") != std::string::npos,
               "T4-04: --epochs is rejected in --load mode");
    }
    {
        const fs::path ds = dir / "tiny_train_epochs.txt";
        const fs::path model_out = dir / "epochs_cli.bin";
        std::string data;
        for (int i = 0; i < 40; ++i) data += "a b c d e f g h ";
        expect(write_text(ds, data), "T4-04 fixture: tiny train dataset written");
        std::error_code ec2; fs::remove(model_out, ec2);
        auto r = run_cli_capture({"shade", "--train",
                                  "--data", ds.string().c_str(),
                                  "--model", model_out.string().c_str(),
                                  "--epochs", "1"});
        expect(r.code == 0, "T4-04: --train --epochs 1 exits 0");
        GPTConfig ecfg{}; Tokenizer etok; std::vector<Tensor> ew; GPTResume eres;
        expect(read_gpt_checkpoint(model_out.string(), ecfg, etok, ew, Tokenizer::MAX_BYTES, &eres) && eres.epoch == 1,
               "T4-04: --epochs 1 produces checkpoint epoch 1");

        auto r2 = run_cli_capture({"shade", "--resume",
                                   "--model", model_out.string().c_str(),
                                   "--data", ds.string().c_str(),
                                   "--epochs=2"});
        expect(r2.code == 0, "T4-04: --resume --epochs=2 exits 0");
        GPTConfig ecfg2{}; Tokenizer etok2; std::vector<Tensor> ew2; GPTResume eres2;
        expect(read_gpt_checkpoint(model_out.string(), ecfg2, etok2, ew2, Tokenizer::MAX_BYTES, &eres2) && eres2.epoch == 2,
               "T4-04: resume with larger --epochs continues to epoch 2");
    }

    // ---- TASK 015 / T4-07: conflicting mode flags rejected ----
    {
        auto r = run_cli_capture({"shade", "--train", "--load", model.string().c_str(), "hello"});
        expect(r.code == 1 && r.out.find("ERROR: conflicting mode flags") != std::string::npos,
               "T4-07: --train + --load rejected");
    }
    {
        auto r = run_cli_capture({"shade", "--load", model.string().c_str(), "hello", "--train"});
        expect(r.code == 1 && r.out.find("ERROR: conflicting mode flags") != std::string::npos,
               "T4-07: --load then --train rejected");
    }
    {
        auto r = run_cli_capture({"shade", "--resume", model.string().c_str(), "--load", model.string().c_str(), "hello"});
        expect(r.code == 1 && r.out.find("ERROR: conflicting mode flags") != std::string::npos,
               "T4-07: --resume + --load rejected");
    }
    {
        auto r = run_cli_capture({"shade", "--train", "--resume", model.string().c_str()});
        expect(r.code == 1 && r.out.find("ERROR: conflicting mode flags") != std::string::npos,
               "T4-07: --train + --resume rejected");
    }

    // ---- TASK 014 / T4-06 follow-up: controlled alloc/length errors (no OOM) ----
    {
        auto rbad = [&](void (*hook)()) -> RunResult {
            RunResult rr;
            const fs::path tmp = fs::temp_directory_path() / "shade_infer_throw_cap.txt";
            std::error_code ec; fs::remove(tmp, ec);
            int fd = _open(tmp.string().c_str(), _O_CREAT | _O_TRUNC | _O_WRONLY | _O_BINARY, 0600);
            if (fd < 0) { rr.code = -999; rr.out = "open-failed"; return rr; }
            int oldOut = _dup(1); int oldErr = _dup(2);
            _dup2(fd, 1); _dup2(fd, 2);
            rr.code = infer_gpt(model.string(), "hello", hook) ? 0 : 1;
            fflush(stdout); fflush(stderr);
            _dup2(oldOut, 1); _dup2(oldErr, 2);
            _close(oldOut); _close(oldErr); _close(fd);
            std::ifstream in(tmp, std::ios::binary);
            rr.out.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            fs::remove(tmp, ec);
            return rr;
        };
        auto r1 = rbad([](){ throw std::bad_alloc(); });
        expect(r1.code == 1 && r1.out.find("ERROR: out of memory during inference") != std::string::npos,
               "T4-06: infer_gpt catches std::bad_alloc and returns false");
        auto r2 = rbad([](){ throw std::length_error("test length_error"); });
        expect(r2.code == 1 && r2.out.find("ERROR: inference allocation size is too large") != std::string::npos,
               "T4-06: infer_gpt catches std::length_error and returns false");
    }
    {
        gpt_main_test_throw = [](){ throw std::bad_alloc(); };
        auto r = run_cli_capture({"shade", "--load", model.string().c_str(), "hello"});
        gpt_main_test_throw = nullptr;
        expect(r.code == 1 && r.out.find("ERROR: out of memory") != std::string::npos,
               "T4-06: main catches std::bad_alloc and returns 1");
    }
    {
        gpt_main_test_throw = [](){ throw std::length_error("test length_error"); };
        auto r = run_cli_capture({"shade", "--load", model.string().c_str(), "hello"});
        gpt_main_test_throw = nullptr;
        expect(r.code == 1 && r.out.find("ERROR: allocation size is too large") != std::string::npos,
               "T4-06: main catches std::length_error and returns 1");
    }

    // ---- Control: train-mode default path behavior unchanged (not invoked) ----
    // We do not run train mode here; this test only covers CLI inference guards.

    if (fails) {
        printf("FAILED: %d\n", fails);
        return 1;
    }
    printf("All infer CLI checks passed.\n");
    return 0;
}
