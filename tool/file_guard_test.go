package tool

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

func createSparseFile(t *testing.T, path string, size int64, header []byte) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if len(header) > 0 {
		if _, err := f.Write(header); err != nil {
			t.Fatal(err)
		}
	}
	if err := f.Truncate(size); err != nil {
		t.Fatal(err)
	}
}

func TestReadLargeSparseBinaryFileIsBounded(t *testing.T) {
	dir := t.TempDir()
	const bigSize int64 = 256 << 20 // 256 MiB sparse binary archive
	big := filepath.Join(dir, "bundle.tar")
	createSparseFile(t, big, bigSize, []byte("ustar\x00\x00binary-archive"))

	start := time.Now()
	res := run(t, NewRead(), dir, map[string]any{"file_path": big, "offset": 1, "limit": 50})
	if time.Since(start) > 2*time.Second {
		t.Fatalf("Read on 256MiB binary took too long: %v", time.Since(start))
	}
	out := res.Flatten()
	if !strings.Contains(out, "binary file") || !strings.Contains(out, fmt.Sprintf("%d bytes", bigSize)) {
		t.Fatalf("unexpected Read result: %q", out)
	}
}

func TestReadStreamingOffsetLimitAndLongLine(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "lines.txt")
	var sb strings.Builder
	for i := 1; i <= 500; i++ {
		if i == 102 {
			sb.WriteString(strings.Repeat("x", maxLineLen+500))
			sb.WriteByte('\n')
			continue
		}
		fmt.Fprintf(&sb, "line-%04d\n", i)
	}
	if err := os.WriteFile(p, []byte(sb.String()), 0o644); err != nil {
		t.Fatal(err)
	}

	out := run(t, NewRead(), dir, map[string]any{"file_path": p, "offset": 100, "limit": 4}).Flatten()
	for _, want := range []string{"100\tline-0100", "101\tline-0101", "… [line truncated]", "103\tline-0103"} {
		if !strings.Contains(out, want) {
			t.Fatalf("missing %q in Read output:\n%s", want, out)
		}
	}
	if strings.Contains(out, "line-0104") {
		t.Fatalf("limit exceeded in Read output:\n%s", out)
	}
}

func TestEditAndMultiEditRejectOversizedAndBinary(t *testing.T) {
	dir := t.TempDir()
	bigText := filepath.Join(dir, "huge.txt")
	createSparseFile(t, bigText, DefaultMaxEditBytes+4096, []byte("hello world\n"))

	binFile := filepath.Join(dir, "data.bin")
	if err := os.WriteFile(binFile, []byte("abc\x00def"), 0o644); err != nil {
		t.Fatal(err)
	}

	for _, tcCase := range []struct {
		name string
		path string
		want string
	}{
		{"oversized", bigText, "too large"},
		{"binary", binFile, "binary file"},
	} {
		res := run(t, NewEdit(), dir, map[string]any{"file_path": tcCase.path, "old_string": "a", "new_string": "b"})
		if !res.IsError || !strings.Contains(res.Flatten(), tcCase.want) {
			t.Fatalf("Edit(%s) expected error containing %q, got isErr=%v content=%q", tcCase.name, tcCase.want, res.IsError, res.Flatten())
		}

		res2 := run(t, NewMultiEdit(), dir, map[string]any{
			"file_path": tcCase.path,
			"edits":     []map[string]any{{"old_string": "a", "new_string": "b"}},
		})
		if !res2.IsError || !strings.Contains(res2.Flatten(), tcCase.want) {
			t.Fatalf("MultiEdit(%s) expected error containing %q, got isErr=%v content=%q", tcCase.name, tcCase.want, res2.IsError, res2.Flatten())
		}
	}
}

func TestGrepSurvivesPermissionDeniedAndOversizedArchive(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("chmod 000 permission test is unix-only")
	}
	dir := t.TempDir()
	// 1. Valid matching text file
	hitPath := filepath.Join(dir, "i14752", "notes.txt")
	if err := os.MkdirAll(filepath.Dir(hitPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(hitPath, []byte("node=143.246.59.194\nstatus=ok\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	// 2. Oversized 256 MiB sparse archive (contains pattern in header, exceeds 10MiB limit)
	bigArchive := filepath.Join(dir, "EXPORT", "bundle_bigdata.tar")
	createSparseFile(t, bigArchive, 256<<20, []byte("143.246.59.194\x00tar-payload"))

	// 3. Unreadable directory that makes ripgrep exit 2 (os error 13: Permission denied)
	unreadableDir := filepath.Join(dir, "i8357", "panelbk", "cert")
	if err := os.MkdirAll(unreadableDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(unreadableDir, 0o000); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(unreadableDir, 0o755) })

	args := map[string]any{
		"pattern":     `143\.246\.59\.194`,
		"path":        dir,
		"output_mode": "files_with_matches",
		"-i":          true,
		"head_limit":  25,
	}

	// Run A: pure Go bounded streaming path (NORMA_DISABLE_RIPGREP=1)
	t.Run("pure_go_bounded", func(t *testing.T) {
		t.Setenv("NORMA_DISABLE_RIPGREP", "1")
		res := run(t, NewGrep(), dir, args)
		out := res.Flatten()
		if res.IsError {
			t.Fatalf("pure-Go Grep returned error result: %s", out)
		}
		if !strings.Contains(out, "notes.txt") {
			t.Fatalf("expected notes.txt in matches, got: %q", out)
		}
		if strings.Contains(out, "bundle_bigdata.tar") {
			t.Fatalf("oversized archive must be skipped, got: %q", out)
		}
	})

	// Run B: real ripgrep path (if rg is installed on host)
	if rg, err := exec.LookPath("rg"); err == nil {
		t.Run("ripgrep_exit2_no_fallback_oom", func(t *testing.T) {
			res, ok := runWithRipgrep(context.Background(), rg, ripgrepReq{
				pattern:    `143\.246\.59\.194`,
				mode:       "files_with_matches",
				ignoreCase: true,
				root:       dir,
			}, &ToolContext{WorkingDir: dir})
			if !ok {
				t.Fatalf("runWithRipgrep must NOT fall back on partial permission error (exit 2)")
			}
			out := res.Flatten()
			if !strings.Contains(out, "notes.txt") {
				t.Fatalf("expected notes.txt in rg matches, got: %q", out)
			}
			if strings.Contains(out, "bundle_bigdata.tar") {
				t.Fatalf("rg must skip oversized archive via --max-filesize, got: %q", out)
			}
		})
	}
}

func TestGrepRespectsContextCancellation(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "a.txt"), []byte("hello world\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("NORMA_DISABLE_RIPGREP", "1")
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	input, _ := json.Marshal(map[string]any{"pattern": "hello", "path": dir})
	res, err := runGrep(ctx, input, &ToolContext{WorkingDir: dir})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !res.IsError || !strings.Contains(res.Flatten(), "canceled") {
		t.Fatalf("expected cancelled error result, got isErr=%v content=%q", res.IsError, res.Flatten())
	}
}
