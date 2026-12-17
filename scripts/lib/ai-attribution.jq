# Run with -R -r. Prints the input lines that are AI attribution when $matching is true, and
# all the other lines when it is false.
def ai_name:
  "\\b(anthropic|openai|chatgpt|gpt-?[0-9]|codex|copilot|gemini|devin|aider|cursoragent|cursor (agent|ai))\\b"
  + "|\\bclaude([ -]+(code|fable|opus|sonnet|haiku|ai|[0-9][0-9.]*))*\\s*(<|\\]|\\(|$)";
def ai_attribution:
  (test("co-authored-by\\s*:"; "i") and test(ai_name; "i"))
  or test("^[^a-z0-9]*generated (with|by)\\b"; "i")
  or (test("\\bgenerated (with|by)\\b"; "i") and test(ai_name; "i"));
select(ai_attribution == $matching)
