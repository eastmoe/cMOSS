#pragma once

#include "cmoss/core/status.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <string>

namespace cmoss::server {

struct AiPolishConfig {
    bool enabled = false;
    std::string api_url;
    std::string api_key;
    std::string model;
    std::string reasoning_effort = "auto"; // auto | none | minimal | low | medium | high
    int max_context_tokens = 8192;         // 0 = unlimited
    int max_tokens = 2048;
    double temperature = 0.7;
    double top_p = 0.95;
    double presence_penalty = 0.0;
    double frequency_penalty = 0.0;
    int timeout_sec = 120;
    std::string polish_prompt;             // empty => default_ai_polish_prompt()
};

struct AiPolishResult {
    std::string polished_prompt;
    std::string model;
    int64_t elapsed_ms = 0;
};

const std::string& default_ai_polish_prompt();

std::string normalize_chat_completions_url(const std::string& raw_url);

std::string strip_thinking_strict(const std::string& raw_text);

Result<std::string> extract_and_filter_chat_response(const nlohmann::json& resp_json);

std::string compose_polish_user_message(
    const AiPolishConfig& cfg,
    const std::string& user_input,
    const std::string& field_type = "positive");

bool needs_english_prose_rewrite(
    const std::string& prompt,
    const std::string& field_type = "positive");

Result<AiPolishResult> polish_prompt_with_openai(
    const AiPolishConfig& cfg,
    const std::string& user_input,
    const std::string& field_type = "positive");

} // namespace cmoss::server
