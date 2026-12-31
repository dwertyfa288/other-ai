//! Server-sent events, as far as these APIs use them: the `data` of each event.

#[derive(Default)]
pub struct Events {
    line: Vec<u8>,
    data: String,
}

impl Events {
    /// The events `bytes` completed. A network chunk may end anywhere, inside a letter too.
    pub fn feed(&mut self, bytes: &[u8]) -> Vec<String> {
        let mut done = Vec::new();
        for &byte in bytes {
            if byte == b'\n' {
                self.end_line(&mut done);
            } else {
                self.line.push(byte);
            }
        }
        done
    }

    /// The event a stream ended in the middle of, when a server leaves out the last blank line.
    pub fn finish(mut self) -> Vec<String> {
        let mut done = Vec::new();
        self.end_line(&mut done);
        self.end_line(&mut done);
        done
    }

    fn end_line(&mut self, done: &mut Vec<String>) {
        let raw = std::mem::take(&mut self.line);
        let line = String::from_utf8_lossy(&raw);
        let line = line.strip_suffix('\r').unwrap_or(&line);
        if line.is_empty() {
            if !self.data.is_empty() {
                done.push(std::mem::take(&mut self.data));
            }
        } else if let Some(data) = line.strip_prefix("data:") {
            if !self.data.is_empty() {
                self.data.push('\n');
            }
            self.data.push_str(data.strip_prefix(' ').unwrap_or(data));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_survive_any_split() {
        let stream = "event: a\r\ndata: {\"t\":\"привет\"}\r\n\r\n: ping\n\ndata: one\ndata: two\n\ndata: tail";
        for size in [1, 2, 3, 7, 1000] {
            let mut events = Events::default();
            let mut got = Vec::new();
            for chunk in stream.as_bytes().chunks(size) {
                got.extend(events.feed(chunk));
            }
            got.extend(events.finish());
            assert_eq!(
                got,
                ["{\"t\":\"привет\"}", "one\ntwo", "tail"],
                "chunks of {size}"
            );
        }
    }
}
