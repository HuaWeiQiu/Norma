package tool

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
)

// Ripgrep integration: the Grep tool prefers the ripgrep binary when available
// (faster, .gitignore-aware, full ripgrep syntax) and falls back to the pure-Go
// implementation otherwise. Resolution runs once:
//
//  1. an `rg` already on PATH is used as-is;
//  2. otherwise a best-effort `npm install -g @vscode/ripgrep` runs (npm is
//     assumed present) and the installed binary is located;
//  3. on any failure — no npm, install error, binary not found — the pure-Go
//     grep is used, so search always works.
//
// Env controls:
//   - NORMA_DISABLE_RIPGREP=1     force the pure-Go implementation (also used by tests)
//   - NORMA_RIPGREP_NO_INSTALL=1  use an existing rg but never auto-install

var (
	rgOnce     sync.Once
	rgResolved string
)

// RipgrepPath returns the resolved ripgrep binary path, or "" when the pure-Go
// grep should be used. The heavy resolution (detect + optional npm install) runs
// at most once per process.
func RipgrepPath() string {
	if os.Getenv("NORMA_DISABLE_RIPGREP") != "" {
		return ""
	}
	rgOnce.Do(func() { rgResolved = resolveRipgrep() })
	return rgResolved
}

// EnsureRipgrep warms ripgrep resolution so the cost (including a possible npm
// install) is paid at startup rather than on the first Grep call. Hosts may call
// it once at boot. Returns the resolved path ("" = Go fallback).
func EnsureRipgrep() string { return RipgrepPath() }

func resolveRipgrep() string {
	if p, err := exec.LookPath("rg"); err == nil {
		return p
	}
	if os.Getenv("NORMA_RIPGREP_NO_INSTALL") != "" {
		return ""
	}
	return installRipgrepViaNpm()
}

func installRipgrepViaNpm() string {
	if _, err := exec.LookPath("npm"); err != nil {
		return "" // no npm → Go fallback
	}
	cmd := exec.Command("npm", "install", "-g", "@vscode/ripgrep")
	if err := cmd.Run(); err != nil {
		return ""
	}
	if p, err := exec.LookPath("rg"); err == nil {
		return p
	}
	return npmGlobalRipgrep()
}

// npmGlobalRipgrep locates the rg binary vendored by @vscode/ripgrep in the npm
// global root (it exposes no `rg` command, so we resolve the path directly).
func npmGlobalRipgrep() string {
	out, err := exec.Command("npm", "root", "-g").Output()
	if err != nil {
		return ""
	}
	name := "rg"
	if runtime.GOOS == "windows" {
		name = "rg.exe"
	}
	p := filepath.Join(strings.TrimSpace(string(out)), "@vscode", "ripgrep", "bin", name)
	if st, err := os.Stat(p); err == nil && !st.IsDir() {
		return p
	}
	return ""
}

// ripgrepReq carries the parsed Grep parameters for the ripgrep backend.
type ripgrepReq struct {
	pattern, glob, typ, mode         string
	ignoreCase, multiline, showLines bool
	before, after                    int
	root                             string
	headLimit                        *int
	offset                           int
}

// runWithRipgrep runs the query through the rg binary and formats the result.
// Returns ok=false ONLY when rg could not run or rejected syntax, so the caller
// falls back to the bounded Go implementation. Partial I/O errors (rg exit 2,
// e.g. unreadable files or broken symlinks) preserve rg's matches instead of
// falling back and re-scanning huge trees.
func runWithRipgrep(ctx context.Context, rg string, r ripgrepReq, tc *ToolContext) (Result, bool) {
	maxBytes := grepMaxFileBytes()
	args := []string{
		"--color", "never",
		"--no-mmap",
		"--max-filesize", strconv.FormatInt(maxBytes, 10),
	}
	if r.ignoreCase {
		args = append(args, "-i")
	}
	if r.multiline {
		args = append(args, "-U", "--multiline-dotall")
	}
	switch r.mode {
	case "files_with_matches":
		args = append(args, "-l")
	case "count":
		args = append(args, "-c")
	default: // content
		args = append(args, "--no-heading")
		if r.showLines {
			args = append(args, "-n")
		}
		if r.before > 0 {
			args = append(args, "-B", strconv.Itoa(r.before))
		}
		if r.after > 0 {
			args = append(args, "-A", strconv.Itoa(r.after))
		}
	}
	if r.glob != "" {
		args = append(args, "--glob", r.glob)
	}
	if r.typ != "" {
		if _, known := rgFileTypes[strings.ToLower(r.typ)]; known {
			args = append(args, "--type", r.typ)
		} else {
			args = append(args, "--glob", "*."+r.typ) // unknown type → extension glob
		}
	}
	// Run inside root so printed paths are root-relative (matching the Go impl).
	dir, target := r.root, "."
	if st, err := os.Stat(r.root); err == nil && !st.IsDir() {
		dir, target = filepath.Dir(r.root), filepath.Base(r.root)
	}
	// `-e pattern --` keeps a pattern/path starting with '-' from being read as a flag.
	args = append(args, "-e", r.pattern, "--", target)

	if ctx == nil {
		ctx = context.Background()
	}
	var cancel context.CancelFunc
	if _, hasDeadline := ctx.Deadline(); !hasDeadline {
		ctx, cancel = context.WithTimeout(ctx, DefaultRipgrepTimeout)
		defer cancel()
	}

	cmd := exec.CommandContext(ctx, rg, args...)
	cmd.Dir = dir
	stdout := &cappedBuffer{limit: DefaultRipgrepMaxOutputBytes}
	stderr := &cappedBuffer{limit: 8192}
	cmd.Stdout = stdout
	cmd.Stderr = stderr
	err := cmd.Run()

	partialIOErr := false
	if err != nil {
		if ctx.Err() != nil {
			outStr := strings.TrimRight(stdout.String(), "\n")
			if outStr == "" {
				return Errorf(fmt.Sprintf("Error: Grep cancelled/timed out (%v) searching %s — narrow path or glob.", ctx.Err(), r.root)), true
			}
			partialIOErr = true
		} else {
			var ee *exec.ExitError
			if errors.As(err, &ee) {
				switch ee.ExitCode() {
				case 1:
					return Text("No matches found"), true // rg exit 1 = no matches
				case 2:
					errText := stderr.String()
					if strings.TrimSpace(stdout.String()) != "" || looksLikeRipgrepIOError(errText) {
						partialIOErr = true
					} else {
						return Result{}, false
					}
				default:
					return Result{}, false
				}
			} else {
				return Result{}, false // binary failed to start → Go fallback
			}
		}
	}

	trimmed := strings.TrimRight(stdout.String(), "\n")
	if trimmed == "" {
		if partialIOErr {
			return Text("No matches found (some paths were unreadable or skipped)"), true
		}
		return Text("No matches found"), true
	}
	lines := strings.Split(trimmed, "\n")
	headLimit := 250
	if r.headLimit != nil {
		headLimit = *r.headLimit
	}
	kept, more := applyHeadOffset(lines, headLimit, r.offset)
	res := strings.Join(kept, "\n")
	if len(kept) > 0 {
		res += "\n"
	}
	if more > 0 {
		res += fmt.Sprintf("... [%d more result(s) — page with offset=%d, or head_limit=0 for all] ...\n", more, r.offset+len(kept))
	}
	if stdout.truncated {
		res += fmt.Sprintf("... [ripgrep output capped at %d bytes; narrow path/glob for complete results] ...\n", DefaultRipgrepMaxOutputBytes)
	}
	if partialIOErr {
		if ctx.Err() != nil {
			res += fmt.Sprintf("... [search stopped early: %v; partial matches shown] ...\n", ctx.Err())
		} else {
			res += "... [note: some paths were unreadable and skipped by ripgrep (exit 2)] ...\n"
		}
	}
	return Text(Capture(tc, res)), true
}

func looksLikeRipgrepIOError(stderr string) bool {
	low := strings.ToLower(stderr)
	for _, marker := range []string{
		"permission denied",
		"os error",
		"no such file",
		"too many open files",
		"i/o error",
		"is a directory",
		"broken pipe",
	} {
		if strings.Contains(low, marker) {
			return true
		}
	}
	return false
}
