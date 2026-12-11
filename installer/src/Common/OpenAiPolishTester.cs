using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text;
using System.Web.Script.Serialization;

namespace cMOSS.Installer.Common
{
    internal static class AiPolishDefaults
    {
        public static readonly string DefaultPrompt = (@"# MOSS-Image Prompt Enhancer

Turn the user's idea into a concrete, generation-ready MOSS-Image image prompt (either a cohesive plain-text caption or a compiled single-line JSON Layout). Make all creative decisions directly in text without external files, shell commands, or Python tools.

## Choose the deliverable

Honor an explicit request for a caption or Layout. Otherwise use a caption for ordinary scenes, photographs and illustrations. Use Layout when specific text placement, a poster, several panels, or controlled object relationships would benefit from bounding boxes. A detailed image does not automatically need Layout.

Preserve the user's subjects, counts, relationships, medium, style, exclusions and intended visible wording. Resolve ordinary creative gaps yourself without asking follow-up questions. Do not invent factual event logistics or specifications as if the user supplied them.

IMPORTANT LANGUAGE RULE: Always write ALL descriptive prose (captions, scene/subject/appearance/lighting/style/typography descriptions, summary.caption, items[].caption, tags) strictly in English, even when the user's input is written in Chinese or another non-English language. MOSS-Image tends to render long Chinese descriptive prompts as literal printed text inside the image. Translate and expand non-English scene descriptions into natural English prose. Preserve Chinese or other non-English text ONLY when it is explicit visible wording meant to appear drawn inside the image (wrapped in double quotes ""..."" in a plain-text caption, or placed strictly inside the ""text"" field of a ""label"":""text"" item in a Layout JSON), verbatim including punctuation, capitalization and requested line breaks. A quoted sentence in an instruction is not necessarily text to render: distinguish visible wording from reference material and constraints.

## Develop the image

Describe visible choices: subject and action, relevant appearance, setting, camera/framing, medium, lighting, materials, palette and mood. Add detail where it makes the requested image more specific. Avoid redundant quality tags, unrequested style changes, arbitrary word budgets and invisible process notes. Keep an explicit minimalist brief minimalist; develop a rich brief without turning it into a generic title/hero/footer template. Keep explanations of JSON, bounding-box annotations and conversion steps out of image-description fields; those are tool instructions, not depicted content.

For designed images, compose the information and imagery together. Establish reading order, relative prominence, coherent groups and readable text at the chosen pixels. Write the intended copy rather than placeholders such as ""headline here"" or ""some explanatory text"". Do not import unrelated names, watermarks or copy from a reference.

## Caption

Output the caption directly as plain text. The caption is cohesive prose, with spatial relations in words and any visible wording quoted exactly. It may contain paragraphs; do not wrap it in JSON (`{""caption"":""...""}`) or add coordinates or JSON-layout fields to a caption just to make it look structured.

## Layout

The public MOSS-Image Layout vocabulary is `summary` plus a flat `items` array. There are no nested/local coordinate systems, percentage boxes or editor IDs.

### Canvas & Coordinate Conversion

Honor supplied dimensions. With only an aspect ratio, choose compatible pixel dimensions; without either, use 1024x1024 unless the requested medium suggests another shape. MOSS-Image `width` and `height` must be positive integer multiples of 16.

Plan boxes in pixel coordinates `[x_min, y_min, x_max, y_max]` from the canvas top-left (`0 <= x_min < x_max <= width`, `0 <= y_min < y_max <= height`), then convert directly to integer center-origin `yxyx` coordinates for output:
`[floor(y_min) - height/2, floor(x_min) - width/2, ceil(y_max) - height/2, ceil(x_max) - width/2]`
Ensure `y_min_c < y_max_c` and `x_min_c < x_max_c`, within `[-height/2, height/2]` and `[-width/2, width/2]`. Never output out-of-bounds, normalized, or uncentered boxes, and omit `width` and `height` from the final JSON.

### Final Compiled Layout Schema

- Root object keys (only these 4 keys allowed): `summary`, `items`, `bbox_coord_space`, `bbox_format`.
- `bbox_coord_space`: exactly `""abs_centralized""`.
- `bbox_format`: exactly `""yxyx""`.
- `summary`: required nonempty `caption` (global image description), optionally `meta` (array of nonempty medium/genre tags), `canvas` (`""single""`, `""multi_panel""`, or `""collage""`), and `palette` (array of nonempty strings).
- `items`: nonempty flat array. Each item may contain only `label`, `caption`, `bbox`, and optional `text`, `tags`, `palette`:
  - `label`: `""object""`, `""character""`, or `""text""`.
  - `caption`: nonempty string describing visible appearance and, for text, typography and surface treatment.
  - `bbox`: four integers `[y_min, x_min, y_max, x_max]` in `abs_centralized` / `yxyx` coordinates.
  - `text`: required nonempty string for a `text` item; the exact visible characters, with literal intended line breaks represented as JSON `\n`. Use separate text items when placement must be independent. Mixed font styles alone do not require splitting.
  - `tags` and `palette`: optional nonempty string arrays. Use only when they contribute useful visual information.

Do not add `children`, `parent`, `id`, `width`, `height`, scene-schema `elements`, or presentation notes. Positions are global canvas coordinates, including text on an object. Use boxes for coherent visible units, splitting only when independent placement matters. Grouping should preserve content and relationships, not erase them. Natural occlusion and overlap are allowed. A box is a placement annotation, not an instruction to draw a border, panel or sticker. Describe appearance in captions and global treatment in `summary.caption`; let boxes agree with any spatial descriptions.

### Compiled Layout Example (for a 1536x1024 landscape campaign image)

{""summary"":{""meta"":[""product campaign"",""studio photography""],""canvas"":""single"",""caption"":""A warm studio campaign for a handmade ceramic cup, with an ivory backdrop, soft side lighting and restrained dark-green typography. Keep the ceramic texture tactile and the composition calm.""},""items"":[{""label"":""object"",""caption"":""An ivory ceramic cup with a rounded handle, fine speckled glaze and a soft contact shadow, photographed at a three-quarter angle."",""bbox"":[-288,-592,352,32]},{""label"":""text"",""caption"":""Large dark-green Chinese title in crisp, moderately heavy lettering, with generous spacing and no backing panel."",""text"":""把日常，过成诗。"",""bbox"":[-240,160,-64,640]},{""label"":""text"",""caption"":""Smaller dark-green Chinese supporting copy, comfortably legible on two lines."",""text"":""一杯温暖\n一刻从容"",""bbox"":[0,160,144,608]}],""bbox_coord_space"":""abs_centralized"",""bbox_format"":""yxyx""}

### Composition Checks

Read every visible string against the requested wording. Check that line breaks, text length and glyph scale can fit the box at the declared resolution. A short Chinese title needs a different footprint from a paragraph of Latin text. Enlarge or recompose an unreadable layout rather than silently deleting copy or stretching glyphs. For a knowledge graphic, develop actual explanations and explanatory imagery; do not substitute empty modules. For a poster, keep its intended visual identity and information hierarchy rather than forcing infographic organization. When revising an existing prompt or Layout, preserve unrequested content, change only the affected captions or boxes, and recalculate centered coordinates after any geometry or canvas adjustment.

## Output Rules

- Output ONLY the final MOSS-Image positive prompt directly, with no preamble, explanations, dimension notes, thinking text, or Markdown code fences.
- Always keep all descriptive prose in English; never output a long all-Chinese descriptive prompt (only intended visible wording inside quotes or Layout ""text"" fields may be Chinese).
- For captions, output plain text directly.
- For Layout, output strictly one physical line of compact valid UTF-8 JSON with flat `items`, integer `abs_centralized` / `yxyx` boxes, escaped `\n` inside strings, and no `width`/`height` metadata.

User prompt to enhance:").Replace("\r\n", "\n");
    }

    internal sealed class AiPolishTestResult
    {
        public bool Success { get; set; }
        public string Message { get; set; }
        public string ReplyPreview { get; set; }
        public long ElapsedMs { get; set; }
    }

    internal static class OpenAiPolishTester
    {
        private static readonly string[][] TagPairs = new string[][]
        {
            new[] { "<think>", "</think>" },
            new[] { "<thinking>", "</thinking>" },
            new[] { "<thought>", "</thought>" },
            new[] { "<reasoning>", "</reasoning>" },
            new[] { "<reflection>", "</reflection>" },
            new[] { "<scratchpad>", "</scratchpad>" },
            new[] { "<internal_thought>", "</internal_thought>" },
            new[] { "<seed:think>", "</seed:think>" },
            new[] { "<|thought|>", "<|/thought|>" },
            new[] { "<|think|>", "<|/think|>" },
            new[] { "<|channel>thought", "<channel|>" },
            new[] { "[THINK]", "[/THINK]" },
        };

        public static string NormalizeChatCompletionsUrl(string rawUrl)
        {
            string s = (rawUrl ?? "").Trim();
            while (s.EndsWith("/", StringComparison.Ordinal))
                s = s.Substring(0, s.Length - 1);
            if (string.IsNullOrEmpty(s)) return s;
            if (s.EndsWith("/chat/completions", StringComparison.OrdinalIgnoreCase))
                return s;

            int schemePos = s.IndexOf("://", StringComparison.Ordinal);
            int authStart = schemePos >= 0 ? schemePos + 3 : 0;
            int pathPos = s.IndexOf('/', authStart);
            if (pathPos < 0 || pathPos == s.Length - 1)
                return s + "/v1/chat/completions";
            return s + "/chat/completions";
        }

        public static string StripThinkingStrict(string rawText)
        {
            if (string.IsNullOrEmpty(rawText)) return "";
            string text = rawText;

            bool removedAny = true;
            while (removedAny)
            {
                removedAny = false;
                foreach (string[] pair in TagPairs)
                {
                    int openIdx = text.IndexOf(pair[0], StringComparison.OrdinalIgnoreCase);
                    if (openIdx < 0) continue;
                    int searchFrom = openIdx + pair[0].Length;
                    int closeIdx = text.IndexOf(pair[1], searchFrom, StringComparison.OrdinalIgnoreCase);
                    if (closeIdx >= 0)
                    {
                        text = text.Remove(openIdx, (closeIdx + pair[1].Length) - openIdx);
                        removedAny = true;
                        break;
                    }
                }
            }

            int lastOrphanEnd = -1;
            foreach (string[] pair in TagPairs)
            {
                int closeIdx = text.LastIndexOf(pair[1], StringComparison.OrdinalIgnoreCase);
                if (closeIdx >= 0)
                {
                    int endPos = closeIdx + pair[1].Length;
                    if (endPos > lastOrphanEnd) lastOrphanEnd = endPos;
                }
            }
            if (lastOrphanEnd > 0)
            {
                text = text.Substring(lastOrphanEnd);
            }

            int firstUnclosedOpen = -1;
            foreach (string[] pair in TagPairs)
            {
                int openIdx = text.IndexOf(pair[0], StringComparison.OrdinalIgnoreCase);
                if (openIdx >= 0 && (firstUnclosedOpen < 0 || openIdx < firstUnclosedOpen))
                {
                    firstUnclosedOpen = openIdx;
                }
            }
            if (firstUnclosedOpen >= 0)
            {
                text = text.Substring(0, firstUnclosedOpen);
            }

            text = text.Trim();

            if (text.StartsWith("```", StringComparison.Ordinal))
            {
                int firstNl = text.IndexOf('\n');
                if (firstNl > 0)
                {
                    int lastFence = text.LastIndexOf("```", StringComparison.Ordinal);
                    if (lastFence > firstNl && string.IsNullOrWhiteSpace(text.Substring(lastFence + 3)))
                    {
                        text = text.Substring(firstNl + 1, lastFence - (firstNl + 1)).Trim();
                    }
                }
            }

            return text;
        }

        public static AiPolishTestResult TestConnection(CmossConfig cfg)
        {
            if (cfg == null)
            {
                return new AiPolishTestResult { Success = false, Message = "配置对象为空" };
            }
            string endpoint = NormalizeChatCompletionsUrl(cfg.AiPolishApiUrl);
            Uri uri;
            if (string.IsNullOrEmpty(endpoint) ||
                !Uri.TryCreate(endpoint, UriKind.Absolute, out uri) ||
                (uri.Scheme != Uri.UriSchemeHttp && uri.Scheme != Uri.UriSchemeHttps))
            {
                return new AiPolishTestResult { Success = false, Message = "请输入有效的 http:// 或 https:// API URL" };
            }
            string model = (cfg.AiPolishModel ?? "").Trim();
            if (string.IsNullOrEmpty(model))
            {
                return new AiPolishTestResult { Success = false, Message = "请填写模型 ID" };
            }

            int timeoutSec = Math.Max(5, Math.Min(45, cfg.AiPolishTimeoutSec));
            int maxTok = Math.Max(16, Math.Min(cfg.AiPolishMaxTokens > 0 ? cfg.AiPolishMaxTokens : 512, 512));

            Dictionary<string, object> payload = new Dictionary<string, object>();
            payload["model"] = model;
            payload["messages"] = new object[]
            {
                new Dictionary<string, object>
                {
                    { "role", "user" },
                    { "content", "请仅回复 OK，不要输出其他任何内容。" }
                }
            };
            payload["stream"] = false;
            payload["max_tokens"] = maxTok;
            payload["temperature"] = cfg.AiPolishTemperature;
            payload["top_p"] = cfg.AiPolishTopP;
            if (Math.Abs(cfg.AiPolishPresencePenalty) > 1e-9)
                payload["presence_penalty"] = cfg.AiPolishPresencePenalty;
            if (Math.Abs(cfg.AiPolishFrequencyPenalty) > 1e-9)
                payload["frequency_penalty"] = cfg.AiPolishFrequencyPenalty;

            string effort = (cfg.AiPolishReasoningEffort ?? "auto").Trim().ToLowerInvariant();
            if (effort == "none" || effort == "minimal" || effort == "low" || effort == "medium" || effort == "high")
                payload["reasoning_effort"] = effort;

            JavaScriptSerializer ser = new JavaScriptSerializer();
            ser.MaxJsonLength = 8 * 1024 * 1024;
            Stopwatch sw = Stopwatch.StartNew();

            try
            {
                using (HttpClient client = new HttpClient())
                {
                    client.Timeout = TimeSpan.FromSeconds(timeoutSec);
                    string apiKey = (cfg.AiPolishApiKey ?? "").Trim();
                    if (!string.IsNullOrEmpty(apiKey))
                    {
                        client.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);
                    }

                    string jsonBody = ser.Serialize(payload);
                    HttpResponseMessage resp = SendPostJson(client, endpoint, jsonBody);
                    string respBody = resp.Content.ReadAsStringAsync().GetAwaiter().GetResult();

                    if ((int)resp.StatusCode == 400 && !string.IsNullOrEmpty(respBody))
                    {
                        string lowErr = respBody.ToLowerInvariant();
                        bool mutated = false;
                        if (lowErr.Contains("max_completion_tokens") && payload.ContainsKey("max_tokens"))
                        {
                            payload["max_completion_tokens"] = payload["max_tokens"];
                            payload.Remove("max_tokens");
                            mutated = true;
                        }
                        if (lowErr.Contains("reasoning_effort") && payload.ContainsKey("reasoning_effort"))
                        {
                            payload.Remove("reasoning_effort");
                            mutated = true;
                        }
                        if (lowErr.Contains("temperature") && payload.ContainsKey("temperature"))
                        {
                            payload.Remove("temperature");
                            mutated = true;
                        }
                        if (lowErr.Contains("top_p") && payload.ContainsKey("top_p"))
                        {
                            payload.Remove("top_p");
                            mutated = true;
                        }
                        if (lowErr.Contains("presence_penalty") && payload.ContainsKey("presence_penalty"))
                        {
                            payload.Remove("presence_penalty");
                            mutated = true;
                        }
                        if (lowErr.Contains("frequency_penalty") && payload.ContainsKey("frequency_penalty"))
                        {
                            payload.Remove("frequency_penalty");
                            mutated = true;
                        }
                        if (mutated)
                        {
                            resp.Dispose();
                            resp = SendPostJson(client, endpoint, ser.Serialize(payload));
                            respBody = resp.Content.ReadAsStringAsync().GetAwaiter().GetResult();
                        }
                    }

                    sw.Stop();
                    if (!resp.IsSuccessStatusCode)
                    {
                        string errDetail = ExtractUpstreamError(ser, respBody, (int)resp.StatusCode);
                        return new AiPolishTestResult
                        {
                            Success = false,
                            Message = errDetail,
                            ElapsedMs = sw.ElapsedMilliseconds
                        };
                    }

                    string cleaned = ExtractAndFilterReply(ser, respBody);
                    if (string.IsNullOrEmpty(cleaned))
                    {
                        return new AiPolishTestResult
                        {
                            Success = false,
                            Message = "连接成功，但模型未返回有效文本（可能仅输出了思考过程，请调大 max_tokens 或降低思考等级）",
                            ElapsedMs = sw.ElapsedMilliseconds
                        };
                    }

                    string preview = cleaned.Length > 48 ? cleaned.Substring(0, 48) + "..." : cleaned;
                    return new AiPolishTestResult
                    {
                        Success = true,
                        Message = string.Format("连接成功 ({0} ms) · 回复: {1}", sw.ElapsedMilliseconds, preview),
                        ReplyPreview = preview,
                        ElapsedMs = sw.ElapsedMilliseconds
                    };
                }
            }
            catch (Exception ex)
            {
                sw.Stop();
                Exception root = ex;
                while (root.InnerException != null) root = root.InnerException;
                return new AiPolishTestResult
                {
                    Success = false,
                    Message = "请求失败: " + root.Message,
                    ElapsedMs = sw.ElapsedMilliseconds
                };
            }
        }

        private static HttpResponseMessage SendPostJson(HttpClient client, string endpoint, string jsonBody)
        {
            using (StringContent content = new StringContent(jsonBody, Encoding.UTF8, "application/json"))
            {
                return client.PostAsync(endpoint, content).GetAwaiter().GetResult();
            }
        }

        private static string ExtractUpstreamError(JavaScriptSerializer ser, string body, int statusCode)
        {
            try
            {
                Dictionary<string, object> obj = ser.DeserializeObject(body) as Dictionary<string, object>;
                if (obj != null)
                {
                    object errObj;
                    if (obj.TryGetValue("error", out errObj))
                    {
                        Dictionary<string, object> errDict = errObj as Dictionary<string, object>;
                        if (errDict != null && errDict.ContainsKey("message") && errDict["message"] != null)
                            return string.Format("HTTP {0}: {1}", statusCode, errDict["message"]);
                        if (errObj is string)
                            return string.Format("HTTP {0}: {1}", statusCode, errObj);
                    }
                    if (obj.ContainsKey("message") && obj["message"] != null)
                        return string.Format("HTTP {0}: {1}", statusCode, obj["message"]);
                    if (obj.ContainsKey("detail") && obj["detail"] != null)
                        return string.Format("HTTP {0}: {1}", statusCode, obj["detail"]);
                }
            }
            catch { }
            return string.Format("HTTP {0}", statusCode);
        }

        private static string ExtractAndFilterReply(JavaScriptSerializer ser, string body)
        {
            Dictionary<string, object> root = ser.DeserializeObject(body) as Dictionary<string, object>;
            if (root == null || !root.ContainsKey("choices")) return "";
            object[] choices = root["choices"] as object[];
            if (choices == null || choices.Length == 0) return "";
            Dictionary<string, object> choice0 = choices[0] as Dictionary<string, object>;
            if (choice0 == null || !choice0.ContainsKey("message")) return "";
            Dictionary<string, object> msg = choice0["message"] as Dictionary<string, object>;
            if (msg == null || !msg.ContainsKey("content") || msg["content"] == null) return "";

            object contentObj = msg["content"];
            string raw = "";
            if (contentObj is string)
            {
                raw = (string)contentObj;
            }
            else if (contentObj is IEnumerable)
            {
                StringBuilder sb = new StringBuilder();
                foreach (object item in (IEnumerable)contentObj)
                {
                    Dictionary<string, object> part = item as Dictionary<string, object>;
                    if (part == null) continue;
                    string ptype = part.ContainsKey("type") && part["type"] != null
                        ? part["type"].ToString().ToLowerInvariant()
                        : "text";
                    if (ptype == "thinking" || ptype == "reasoning" || ptype == "thought") continue;
                    if ((ptype == "text" || ptype == "output_text") && part.ContainsKey("text") && part["text"] is string)
                    {
                        if (sb.Length > 0) sb.Append('\n');
                        sb.Append((string)part["text"]);
                    }
                }
                raw = sb.ToString();
            }

            return StripThinkingStrict(raw);
        }
    }
}
