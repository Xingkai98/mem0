import Anthropic from "@anthropic-ai/sdk";
import { LLM, LLMResponse } from "./base";
import { LLMConfig, Message } from "../types";

export class AnthropicLLM implements LLM {
  private client: Anthropic;
  private model: string;
  private maxTokens: number;
  private temperature?: number;
  private topP?: number;

  constructor(config: LLMConfig) {
    const apiKey = config.apiKey || process.env.ANTHROPIC_API_KEY;
    if (!apiKey) {
      throw new Error("Anthropic API key is required");
    }
    // Forward baseURL to the client when set so proxy/gateway users are
    // honored (parity with the OpenAI provider and the Python fix in #5626).
    const clientArgs: { apiKey: string; baseURL?: string } = { apiKey };
    if (config.baseURL) {
      clientArgs.baseURL = config.baseURL;
    }
    this.client = new Anthropic(clientArgs);
    this.model = config.model || "claude-sonnet-4-6";
    // Defaults mirror the Python provider's AnthropicConfig
    // (max_tokens=2000, temperature=0.1, top_p omitted).
    this.maxTokens = config.maxTokens ?? 2000;
    this.temperature = config.temperature ?? 0.1;
    this.topP = config.topP;
  }

  async generateResponse(
    messages: Message[],
    responseFormat?: { type: string },
    tools?: any[],
  ): Promise<string | LLMResponse> {
    // Extract system message if present
    const systemMessage = messages.find((msg) => msg.role === "system");
    const otherMessages = messages.filter((msg) => msg.role !== "system");

    // Track whether we are prefilling the assistant to steer JSON output.
    // When responseFormat is json_object, append a prefill message to
    // nudge the model into producing raw JSON without markdown fences.
    let jsonPrefill = false;
    const systemParts: string[] = [];
    if (typeof systemMessage?.content === "string" && systemMessage.content) {
      systemParts.push(systemMessage.content);
    }

    if (responseFormat?.type === "json_object") {
      const jsonInstruction =
        "\n\nYou must respond with valid JSON only, with no other text.";
      systemParts.push(jsonInstruction);
      jsonPrefill = true;
    }

    const system = systemParts.length > 0 ? systemParts.join("") : undefined;

    const anthropicMessages: Anthropic.MessageParam[] = otherMessages.map(
      (msg) => ({
        role: msg.role as "user" | "assistant",
        content:
          typeof msg.content === "string"
            ? msg.content
            : msg.content.image_url.url,
      }),
    );

    // Prefill with opening brace so the model continues in JSON mode
    // (parity with the Python json_object fix in #5820).
    if (jsonPrefill) {
      anthropicMessages.push({ role: "assistant", content: "{" });
    }

    const params: Anthropic.MessageCreateParamsNonStreaming = {
      model: this.model,
      messages: anthropicMessages,
      system,
      max_tokens: this.maxTokens,
    };

    // Anthropic rejects requests that include both temperature and top_p;
    // prefer temperature, matching the Python provider's _get_common_params.
    if (this.temperature !== undefined) {
      params.temperature = this.temperature;
    } else if (this.topP !== undefined) {
      params.top_p = this.topP;
    }

    if (tools) {
      params.tools = tools;
      params.tool_choice = { type: "auto" };
    }

    const response = await this.client.messages.create(params);

    if (tools) {
      let content = "";
      const toolCalls: Array<{ name: string; arguments: string }> = [];

      for (const block of response.content) {
        if (block.type === "text") {
          content = block.text;
        } else if (block.type === "tool_use") {
          toolCalls.push({
            name: block.name,
            arguments: JSON.stringify(block.input),
          });
        }
      }

      return { content, role: "assistant", toolCalls };
    }

    const firstBlock = response.content[0];
    if (firstBlock.type === "text") {
      // Re-prepend the prefill brace so callers receive a complete JSON
      // payload.  extractJson() is robust against leading non-JSON
      // characters, but a complete payload is the safer default.
      return jsonPrefill ? "{" + firstBlock.text : firstBlock.text;
    } else {
      throw new Error("Unexpected response type from Anthropic API");
    }
  }

  async generateChat(messages: Message[]): Promise<LLMResponse> {
    const response = await this.generateResponse(messages);
    if (typeof response === "string") {
      return { content: response, role: "assistant" };
    }
    return response;
  }
}
