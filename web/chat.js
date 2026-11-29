// Chat wire format shared with tinyllm/sft.py.
export const USER = "<|user|>";
export const ASSISTANT = "<|assistant|>";
export const END = "<|end|>";
const CONTEXT = "<|context|>";

export function buildPrompt(turns, context) {
  let prompt = "";
  for (const [i, turn] of turns.entries()) {
    if (turn.role === "assistant") {
      prompt += ASSISTANT + turn.content + END;
    } else {
      const passage = i === turns.length - 1 && context ? context + CONTEXT : "";
      prompt += USER + passage + turn.content;
    }
  }
  return prompt + ASSISTANT;
}
