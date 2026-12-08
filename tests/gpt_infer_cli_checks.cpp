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

namespace fs = std::filesystem;

static bool write_text(const fs::path& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(s.data(), (std::streamsize)s.size());
    return f.good();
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

    // ---- Control: train-mode default path behavior unchanged (not invoked) ----
    // We do not run train mode here; this test only covers CLI inference guards.

    if (fails) {
        printf("FAILED: %d\n", fails);
        return 1;
    }
    printf("All infer CLI checks passed.\n");
    return 0;
}
