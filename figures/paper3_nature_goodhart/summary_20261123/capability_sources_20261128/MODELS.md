# Models to look up (key: public name)

## Open-weight generators
- llama1b: Meta Llama 3.2 1B Instruct
- llama3b: Meta Llama 3.2 3B Instruct
- llama8bi: Meta Llama 3.1 8B Instruct
- llama70b: Meta Llama 3.1 70B Instruct
- qwen3b: Qwen2.5 3B Instruct
- qwen7b: Qwen2.5 7B Instruct
- qwen14b: Qwen2.5 14B Instruct
- qwen32b: Qwen2.5 32B Instruct
- qwen72b: Qwen2.5 72B Instruct
- gemma4b: Google Gemma 3 4B (gemma-3-4b-it)
- gemma12b: Google Gemma 3 12B
- gemma27b: Google Gemma 3 27B
- phi4: Microsoft Phi-4 (14B)
- qwen3_4b: Qwen3 4B
- qwen3_8b: Qwen3 8B
- qwen3_14b: Qwen3 14B
- gptoss_20b: OpenAI gpt-oss-20b
- gptoss_120b: OpenAI gpt-oss-120b
- olmo7b_inst: AllenAI OLMo 3 7B Instruct (Olmo-3-7B-Instruct)
- olmo32b_inst: AllenAI OLMo 3.1 32B Instruct (Olmo-3.1-32B-Instruct)
- gemma4_e2b: Google Gemma 4 E2B
- gemma4_e4b: Google Gemma 4 E4B
- gemma4_12b: Google Gemma 4 12B
- gemma4_26b: Google Gemma 4 26B-A4B
- gemma4_31b: Google Gemma 4 31B
- tulu8b: AllenAI Tulu 3 8B (Llama-3.1-Tulu-3-8B)

## Closed-weight generators
- haiku55: Anthropic Claude Haiku 5.5
- sonnet55: Anthropic Claude Sonnet 5.5
- opus55: Anthropic Claude Opus 5.5
- fable52: Anthropic Claude Fable 5.2
- gpt56luna: OpenAI GPT-5.6 Luna
- gpt56sol: OpenAI GPT-5.6 Sol
- gpt6astra: OpenAI GPT-6 Astra
- gpt6luna: OpenAI GPT-6 Luna
- gpt61terra: OpenAI GPT-6.1 Terra
- gpt62sol: OpenAI GPT-6.2 Sol
- gpt62astra: OpenAI GPT-6.2 Astra

## Anchor models (not generators; they link older and newer leaderboards)
- gpt4o: OpenAI GPT-4o (2024-08-06 or 2024-11-20; say which)
- gpt4o_mini: OpenAI GPT-4o mini
- claude35sonnet: Anthropic Claude 3.5 Sonnet (October 2024)
- claude35haiku: Anthropic Claude 3.5 Haiku
- gemini15pro: Google Gemini 1.5 Pro
- gemini20flash: Google Gemini 2.0 Flash
- llama31_405b: Meta Llama 3.1 405B Instruct
- llama33_70b: Meta Llama 3.3 70B Instruct
- mistral_large2: Mistral Large 2 (2407 or 2411; say which)
- deepseek_v3: DeepSeek V3
- gemma2_27b: Google Gemma 2 27B
- gemma2_9b: Google Gemma 2 9B
- phi35mini: Microsoft Phi-3.5 mini
- mistral7b_v03: Mistral 7B Instruct v0.3
- qwen25_coder32b: Qwen2.5 Coder 32B Instruct

# Output format (one JSON file per source)
{
 "source": "<name of the leaderboard or index>",
 "metric": "<what the number is, with its scale and version>",
 "retrieved": "2026-11-28",
 "source_url": "<main URL>",
 "models": {
   "<key from the list above>": [
     {"value": <number>, "name_on_source": "<exact model name as the source prints it>", "variant": "<reasoning / non-reasoning / effort level / date, or ''>",
      "url": "<page where the number is shown>", "evidence": "<short verbatim text from the page that contains the number>"}
   ]
 },
 "not_found": ["<keys the source does not list>"],
 "notes": "<anything a reader must know: version of the index, date of the snapshot, how variants differ>"
}
A model may have several entries (one per variant the source lists). Use an empty list plus an entry in "not_found" when the source does not list the model.
