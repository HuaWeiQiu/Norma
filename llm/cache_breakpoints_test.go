package llm

import (
	"encoding/json"
	"strings"
	"testing"
)

func countJSONCacheControls(v any) int {
	switch x := v.(type) {
	case map[string]any:
		n := 0
		if _, ok := x["cache_control"]; ok {
			n++
		}
		for _, child := range x {
			n += countJSONCacheControls(child)
		}
		return n
	case []any:
		n := 0
		for _, child := range x {
			n += countJSONCacheControls(child)
		}
		return n
	default:
		return 0
	}
}

func TestAnthropicMultiTurnCacheBreakpoints(t *testing.T) {
	p := &anthropicProvider{cfg: Config{Format: FormatAnthropic, Model: "claude-sonnet-4-5"}}
	origMsgs := []Message{
		UserText("initial prompt"),
		{Role: RoleAssistant, Content: []ContentBlock{
			TextBlock("running bash"),
			{Type: BlockToolUse, ID: "tu1", Name: "Bash", Input: json.RawMessage(`{"command":"id"}`)},
		}},
		{Role: RoleUser, Content: []ContentBlock{
			ToolResultText("tu1", "uid=0(root)", false),
		}},
	}
	req := CompletionRequest{
		System:          []string{"static role", "dynamic intent"},
		DynamicBoundary: 1,
		Tools: []ToolSchema{
			{Name: "Read", Description: "read file", InputSchema: map[string]any{"type": "object"}},
			{Name: "Bash", Description: "run shell", InputSchema: map[string]any{"type": "object"}},
		},
		Messages: origMsgs,
	}

	raw, err := p.buildBody(req, true)
	if err != nil {
		t.Fatalf("buildBody: %v", err)
	}

	var parsed map[string]any
	if err := json.Unmarshal(raw, &parsed); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	// Total breakpoints across system + tools + messages must be 3 (<= 4).
	if total := countJSONCacheControls(parsed); total != 3 {
		t.Fatalf("total cache_control blocks = %d, want 3\nbody=%s", total, raw)
	}

	// 1. System static prefix cached, dynamic tail uncached.
	sys := parsed["system"].([]any)
	if len(sys) != 2 {
		t.Fatalf("system len=%d, want 2", len(sys))
	}
	sys0 := sys[0].(map[string]any)
	sys1 := sys[1].(map[string]any)
	if cc, _ := sys0["cache_control"].(map[string]any); cc["type"] != "ephemeral" {
		t.Fatalf("system[0].cache_control = %v, want ephemeral", sys0["cache_control"])
	}
	if _, ok := sys1["cache_control"]; ok {
		t.Fatalf("system[1] should not have cache_control")
	}

	// 2. Last tool cached, earlier tools uncached.
	tools := parsed["tools"].([]any)
	if len(tools) != 2 {
		t.Fatalf("tools len=%d, want 2", len(tools))
	}
	if _, ok := tools[0].(map[string]any)["cache_control"]; ok {
		t.Fatalf("tools[0] should not have cache_control")
	}
	if cc, _ := tools[1].(map[string]any)["cache_control"].(map[string]any); cc["type"] != "ephemeral" {
		t.Fatalf("tools[1].cache_control = %v, want ephemeral", tools[1].(map[string]any)["cache_control"])
	}

	// 3. Trailing message's last content block cached, earlier messages uncached.
	msgs := parsed["messages"].([]any)
	if len(msgs) != 3 {
		t.Fatalf("messages len=%d, want 3", len(msgs))
	}
	if countJSONCacheControls(msgs[0]) != 0 || countJSONCacheControls(msgs[1]) != 0 {
		t.Fatalf("non-trailing messages should not carry cache_control: %s", raw)
	}
	lastContent := msgs[2].(map[string]any)["content"].([]any)
	lastBlock := lastContent[len(lastContent)-1].(map[string]any)
	if cc, _ := lastBlock["cache_control"].(map[string]any); cc["type"] != "ephemeral" {
		t.Fatalf("trailing block cache_control = %v, want ephemeral", lastBlock["cache_control"])
	}

	// Caller message slice must remain untouched.
	if len(origMsgs) != 3 || origMsgs[2].Content[0].Type != BlockToolResult {
		t.Fatalf("caller messages mutated: %+v", origMsgs)
	}
}

func TestAnthropicStringOnlyPromotionAndNoCallerMutation(t *testing.T) {
	p := &anthropicProvider{cfg: Config{Format: FormatAnthropic, Model: "claude-sonnet-4-5"}}
	// Simulate an untyped text-only block inside a caller-owned slice.
	callerContent := []ContentBlock{{Text: "plain user text"}}
	req := CompletionRequest{
		Messages: []Message{{Role: RoleUser, Content: callerContent}},
	}

	raw, err := p.buildBody(req, false)
	if err != nil {
		t.Fatalf("buildBody: %v", err)
	}

	var parsed map[string]any
	if err := json.Unmarshal(raw, &parsed); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	msgs := parsed["messages"].([]any)
	blocks := msgs[0].(map[string]any)["content"].([]any)
	b0 := blocks[0].(map[string]any)
	if b0["type"] != "text" || b0["text"] != "plain user text" {
		t.Fatalf("promoted block = %v, want type=text text='plain user text'", b0)
	}
	if cc, _ := b0["cache_control"].(map[string]any); cc["type"] != "ephemeral" {
		t.Fatalf("promoted block cache_control = %v, want ephemeral", b0["cache_control"])
	}
	// Caller slice must not have been mutated in place.
	if callerContent[0].Type != "" {
		t.Fatalf("caller content block Type was mutated to %q", callerContent[0].Type)
	}
}

func TestAnthropicCacheBreakpointSkipsThinkingBlock(t *testing.T) {
	p := &anthropicProvider{cfg: Config{Format: FormatAnthropic, Model: "claude-sonnet-4-5", ThinkingType: "enabled"}}
	req := CompletionRequest{
		Messages: []Message{
			UserText("hi"),
			{Role: RoleAssistant, Content: []ContentBlock{
				{Type: BlockThinking, Thinking: "deep thought", Signature: "sig"},
			}},
		},
	}

	raw, err := p.buildBody(req, true)
	if err != nil {
		t.Fatalf("buildBody: %v", err)
	}
	var parsed map[string]any
	if err := json.Unmarshal(raw, &parsed); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	msgs := parsed["messages"].([]any)
	asstBlock := msgs[1].(map[string]any)["content"].([]any)[0].(map[string]any)
	if _, ok := asstBlock["cache_control"]; ok {
		t.Fatalf("thinking block must never receive cache_control: %s", raw)
	}
	userBlock := msgs[0].(map[string]any)["content"].([]any)[0].(map[string]any)
	if cc, _ := userBlock["cache_control"].(map[string]any); cc["type"] != "ephemeral" {
		t.Fatalf("fallback cacheable user block should receive cache_control: %s", raw)
	}
}

func TestAnthropicCacheBreakpointHardLimitFour(t *testing.T) {
	for _, preSystem := range []int{3, 4, 5} {
		var sys []anthropicSystemBlock
		for i := 0; i < preSystem; i++ {
			sys = append(sys, anthropicSystemBlock{
				Type:         "text",
				Text:         "sys",
				CacheControl: ephemeralCacheControl(),
			})
		}
		body := anthropicReq{
			Model:  "claude-sonnet-4-5",
			System: sys,
			Tools: []anthropicTool{
				{Name: "Bash", Description: "run", InputSchema: map[string]any{"type": "object"}},
			},
			Messages: []anthropicMessage{
				{Role: RoleUser, Content: []anthropicContentBlock{{Type: BlockText, Text: "go"}}},
			},
			MaxTokens: 1024,
		}
		applyAnthropicCacheBreakpoints(&body)

		raw, err := json.Marshal(body)
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		var parsed map[string]any
		if err := json.Unmarshal(raw, &parsed); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		total := countJSONCacheControls(parsed)
		if total > maxAnthropicCacheBreakpoints {
			t.Fatalf("preSystem=%d: total cache_control=%d exceeds Anthropic limit %d\nbody=%s",
				preSystem, total, maxAnthropicCacheBreakpoints, raw)
		}
		if total != maxAnthropicCacheBreakpoints {
			t.Fatalf("preSystem=%d: total cache_control=%d, want %d", preSystem, total, maxAnthropicCacheBreakpoints)
		}
	}
}

func TestOpenAIPromptCacheKeyRelaySafetyAndOfficialHost(t *testing.T) {
	reqBase := CompletionRequest{
		System:          []string{"static role", "dynamic intent A"},
		DynamicBoundary: 1,
		Messages:        []Message{UserText("go")},
	}

	// 1. Third-party / relay hosts (NewAPI/Sub2API/DeepSeek) with no explicit key MUST omit prompt_cache_key.
	for _, relayURL := range []string{
		"https://newapi.example.com/v1",
		"https://sub2api.internal:3000/v1",
		"https://api.deepseek.com/v1",
		"http://127.0.0.1:8080/v1",
	} {
		p := &openaiProvider{cfg: Config{Format: FormatOpenAI, BaseURL: relayURL, Model: "gpt-4o"}}
		raw, err := p.buildBody(reqBase, true)
		if err != nil {
			t.Fatalf("relay %s buildBody: %v", relayURL, err)
		}
		var parsed map[string]any
		if err := json.Unmarshal(raw, &parsed); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		if _, exists := parsed["prompt_cache_key"]; exists {
			t.Fatalf("relay %s must NOT emit prompt_cache_key unprompted: %s", relayURL, raw)
		}
	}

	// 2. Official api.openai.com emits a deterministic key stable across dynamic suffix changes.
	pOfficial := &openaiProvider{cfg: Config{Format: FormatOpenAI, BaseURL: "https://api.openai.com/v1", Model: "gpt-4o"}}
	rawA, err := pOfficial.buildBody(reqBase, true)
	if err != nil {
		t.Fatalf("official A buildBody: %v", err)
	}
	reqB := reqBase
	reqB.System = []string{"static role", "dynamic intent B with different payload"}
	rawB, err := pOfficial.buildBody(reqB, true)
	if err != nil {
		t.Fatalf("official B buildBody: %v", err)
	}
	var mA, mB map[string]any
	_ = json.Unmarshal(rawA, &mA)
	_ = json.Unmarshal(rawB, &mB)
	keyA, _ := mA["prompt_cache_key"].(string)
	keyB, _ := mB["prompt_cache_key"].(string)
	if keyA == "" || keyA != keyB {
		t.Fatalf("official api.openai.com prompt_cache_key mismatch: A=%q B=%q", keyA, keyB)
	}

	// 3. Explicit Config.PromptCacheKey and CompletionRequest.PromptCacheKey override work even on relay URLs.
	pCfg := &openaiProvider{cfg: Config{Format: FormatOpenAI, BaseURL: "https://relay.example.com/v1", Model: "gpt-4o", PromptCacheKey: "cfg-key"}}
	rawCfg, _ := pCfg.buildBody(reqBase, true)
	var mCfg map[string]any
	_ = json.Unmarshal(rawCfg, &mCfg)
	if mCfg["prompt_cache_key"] != "cfg-key" {
		t.Fatalf("explicit config key got %v, want cfg-key", mCfg["prompt_cache_key"])
	}

	reqOverride := reqBase
	reqOverride.PromptCacheKey = "req-key"
	rawReq, _ := pCfg.buildBody(reqOverride, true)
	var mReq map[string]any
	_ = json.Unmarshal(rawReq, &mReq)
	if mReq["prompt_cache_key"] != "req-key" {
		t.Fatalf("explicit request key got %v, want req-key", mReq["prompt_cache_key"])
	}
}

func TestOpenAIDynamicBoundarySystemPrefixByteStable(t *testing.T) {
	p := &openaiProvider{cfg: Config{Format: FormatOpenAI, BaseURL: "https://relay.example.com/v1", Model: "deepseek-chat"}}
	staticSegs := []string{"segment one\nline2", "segment two"}
	wantPrefix := joinSystem(staticSegs)

	variants := [][]string{
		{"segment one\nline2", "segment two"},
		{"segment one\nline2", "segment two", ""},
		{"segment one\nline2", "segment two", "intent #1 dynamic"},
		{"segment one\nline2", "segment two", "intent #2 dynamic", "extra dynamic"},
	}

	for idx, segs := range variants {
		raw, err := p.buildBody(CompletionRequest{
			System:          segs,
			DynamicBoundary: 2,
			Messages:        []Message{UserText("go")},
		}, false)
		if err != nil {
			t.Fatalf("variant %d buildBody: %v", idx, err)
		}
		var parsed struct {
			Messages []oaMessage `json:"messages"`
		}
		if err := json.Unmarshal(raw, &parsed); err != nil {
			t.Fatalf("variant %d unmarshal: %v", idx, err)
		}
		if len(parsed.Messages) < 2 || parsed.Messages[0].Role != "system" {
			t.Fatalf("variant %d missing leading system message: %+v", idx, parsed.Messages)
		}
		sysContent := parsed.Messages[0].Content
		if !strings.HasPrefix(sysContent, wantPrefix) {
			t.Fatalf("variant %d system prefix diverged:\ngot:  %q\nwant prefix: %q", idx, sysContent, wantPrefix)
		}
	}
}
