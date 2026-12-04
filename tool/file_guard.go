package tool

import (
	"bufio"
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
	"time"
)

const (
	// DefaultMaxEditBytes caps in-memory file reads for Edit/MultiEdit so a
	// huge archive or dump can never OOM the host process.
	DefaultMaxEditBytes int64 = 10 * 1024 * 1024 // 10 MiB

	// DefaultMaxGrepFileBytes caps per-file size for both ripgrep (--max-filesize)
	// and the pure-Go Grep fallback.
	DefaultMaxGrepFileBytes int64 = 10 * 1024 * 1024 // 10 MiB

	// DefaultRipgrepMaxOutputBytes bounds stdout buffered from ripgrep so a
	// broad pattern over a massive tree cannot OOM the parent Go process.
	DefaultRipgrepMaxOutputBytes = 16 * 1024 * 1024 // 16 MiB

	// DefaultRipgrepTimeout bounds a single Grep invocation when the caller's
	// context carries no tighter deadline.
	DefaultRipgrepTimeout = 60 * time.Second

	// maxGrepLineBytes bounds a single line buffered during pure-Go streaming Grep.
	maxGrepLineBytes = 1 * 1024 * 1024 // 1 MiB
)

// grepMaxFileBytes returns the per-file size limit for Grep (env-overridable
// via NORMA_GREP_MAX_FILESIZE_BYTES for testing or tuning).
func grepMaxFileBytes() int64 {
	if raw := strings.TrimSpace(os.Getenv("NORMA_GREP_MAX_FILESIZE_BYTES")); raw != "" {
		if v, err := strconv.ParseInt(raw, 10, 64); err == nil && v > 0 {
			return v
		}
	}
	return DefaultMaxGrepFileBytes
}

// sniffBinaryFile reads at most the first 8000 bytes of f to detect NUL bytes
// and rewinds f to offset 0. It uses O(1) memory regardless of file size.
func sniffBinaryFile(f *os.File) (bool, error) {
	var buf [8000]byte
	n, err := f.Read(buf[:])
	if err != nil && !errors.Is(err, io.EOF) {
		return false, err
	}
	if _, serr := f.Seek(0, io.SeekStart); serr != nil {
		return false, serr
	}
	return isBinary(buf[:n]), nil
}

// readBoundedTextFile opens path, enforces a hard byte limit and binary check
// BEFORE loading the file into memory, and reads via io.LimitReader so a
// concurrently growing file cannot bypass the cap.
func readBoundedTextFile(path, displayPath string, maxBytes int64) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("Error reading %s: %w", displayPath, err)
	}
	defer f.Close()

	info, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("Error reading %s: %w", displayPath, err)
	}
	if info.IsDir() {
		return nil, fmt.Errorf("Error: %s is a directory, not a file", displayPath)
	}
	if info.Size() > maxBytes {
		return nil, fmt.Errorf("Error: %s is too large (%d bytes; max %d bytes for in-memory editing)", displayPath, info.Size(), maxBytes)
	}
	bin, err := sniffBinaryFile(f)
	if err != nil {
		return nil, fmt.Errorf("Error reading %s: %w", displayPath, err)
	}
	if bin {
		return nil, fmt.Errorf("Error: %s appears to be a binary file (%d bytes); refusing text edit", displayPath, info.Size())
	}
	data, err := io.ReadAll(io.LimitReader(f, maxBytes+1))
	if err != nil {
		return nil, fmt.Errorf("Error reading %s: %w", displayPath, err)
	}
	if int64(len(data)) > maxBytes {
		return nil, fmt.Errorf("Error: %s exceeded max size (%d bytes) while reading", displayPath, maxBytes)
	}
	return data, nil
}

// readLineBounded reads one '\n'-delimited line from r, keeping at most maxKeep
// bytes in memory and draining any excess bytes of an overlong line in constant
// space. Trailing '\n' is stripped; hadNewline reports whether a '\n' was read.
func readLineBounded(r *bufio.Reader, maxKeep int) (line string, truncated bool, hadNewline bool, eof bool, err error) {
	var b strings.Builder
	for {
		frag, rerr := r.ReadSlice('\n')
		if len(frag) > 0 {
			if frag[len(frag)-1] == '\n' {
				hadNewline = true
				frag = frag[:len(frag)-1]
			}
			if maxKeep > 0 {
				rem := maxKeep - b.Len()
				if rem > 0 {
					if len(frag) > rem {
						b.Write(frag[:rem])
						truncated = true
					} else {
						b.Write(frag)
					}
				} else if len(frag) > 0 {
					truncated = true
				}
			}
		}
		if errors.Is(rerr, bufio.ErrBufferFull) {
			continue
		}
		if errors.Is(rerr, io.EOF) {
			if b.Len() == 0 && !hadNewline {
				return "", false, false, true, nil
			}
			return b.String(), truncated, hadNewline, false, nil
		}
		if rerr != nil {
			return "", false, false, false, rerr
		}
		return b.String(), truncated, hadNewline, false, nil
	}
}

// cappedBuffer writes up to limit bytes into buf and silently discards the rest
// (setting truncated=true) so child processes writing huge output cannot OOM Go.
type cappedBuffer struct {
	buf       bytes.Buffer
	limit     int
	truncated bool
}

func (c *cappedBuffer) Write(p []byte) (int, error) {
	if c.limit <= 0 {
		return len(p), nil
	}
	rem := c.limit - c.buf.Len()
	if rem > 0 {
		if len(p) <= rem {
			_, _ = c.buf.Write(p)
		} else {
			_, _ = c.buf.Write(p[:rem])
			c.truncated = true
		}
	} else if len(p) > 0 {
		c.truncated = true
	}
	return len(p), nil
}

func (c *cappedBuffer) String() string { return c.buf.String() }
