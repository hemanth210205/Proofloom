// An incremental Server-Sent Events parser (WHATWG "event stream interpretation"): feed it
// decoded text chunks of any size; it emits complete messages. Handles LF, CR and CRLF line
// endings, multi-line `data:`, comments (`: keepalive`), `id:`, `event:` and `retry:`.

export interface SseMessage {
  id: string | null;        // the id field of this message, if present
  event: string;            // "message" when the stream gives none
  data: string;             // data lines joined with "\n"
}

export interface SseParser {
  push(chunk: string): SseMessage[];
  /** the last id the stream set (persists across messages, as per the spec) */
  lastEventId(): string | null;
  /** comments seen since the last call (heartbeats) */
  takeComments(): number;
}

export function createSseParser(): SseParser {
  let buffer = "";
  let dataLines: string[] = [];
  let event = "";
  let id: string | null = null;
  let lastId: string | null = null;
  let hasId = false;
  let comments = 0;

  function dispatch(out: SseMessage[]) {
    if (dataLines.length === 0 && !event && !hasId) {
      return;
    }
    if (hasId) lastId = id;
    if (dataLines.length > 0 || event) {
      out.push({ id: hasId ? id : null, event: event || "message", data: dataLines.join("\n") });
    }
    dataLines = [];
    event = "";
    id = null;
    hasId = false;
  }

  function line(text: string, out: SseMessage[]) {
    if (text === "") {
      dispatch(out);
      return;
    }
    if (text.startsWith(":")) {
      comments += 1;
      return;
    }
    const colon = text.indexOf(":");
    const field = colon === -1 ? text : text.slice(0, colon);
    let value = colon === -1 ? "" : text.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "data") dataLines.push(value);
    else if (field === "event") event = value;
    else if (field === "id" && !value.includes("\0")) {
      id = value;
      hasId = true;
    }
    // "retry" and unknown fields are ignored (reconnect timing is the client's policy)
  }

  return {
    push(chunk: string) {
      const out: SseMessage[] = [];
      buffer += chunk;
      for (;;) {
        const match = /\r\n|\r|\n/.exec(buffer);
        if (!match) break;
        // a lone CR at the very end may be the first half of CRLF: wait for more input
        if (match[0] === "\r" && match.index === buffer.length - 1) break;
        line(buffer.slice(0, match.index), out);
        buffer = buffer.slice(match.index + match[0].length);
      }
      return out;
    },
    lastEventId: () => lastId,
    takeComments() {
      const n = comments;
      comments = 0;
      return n;
    },
  };
}
