//! A small JSON reader, enough for sheet specs (fafnest writes its JSON by hand and has no serde dependency).

use crate::svg::P;

#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn parse(s: &str) -> Result<Json, String> {
        let mut p = Parser { b: s.as_bytes(), i: 0 };
        let v = p.value()?;
        p.ws();
        if p.i != p.b.len() {
            return Err(format!("trailing characters at byte {}", p.i));
        }
        Ok(v)
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(kv) => kv.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(v) => Some(v),
            _ => None,
        }
    }

    pub fn num(&self) -> Option<f64> {
        match self {
            Json::Num(x) => Some(*x),
            _ => None,
        }
    }

    /// [x, y]
    pub fn point(&self) -> Option<P> {
        match self.arr()? {
            [x, y] => Some([x.num()?, y.num()?]),
            _ => None,
        }
    }

    /// [[x, y], ...]
    pub fn points(&self) -> Option<Vec<P>> {
        self.arr()?.iter().map(Json::point).collect()
    }
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn err<T>(&self, what: &str) -> Result<T, String> {
        Err(format!("{what} at byte {}", self.i))
    }

    fn lit(&mut self, word: &str, v: Json) -> Result<Json, String> {
        if self.b[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            Ok(v)
        } else {
            self.err("unexpected token")
        }
    }

    fn value(&mut self) -> Result<Json, String> {
        self.ws();
        match self.b.get(self.i) {
            None => self.err("unexpected end"),
            Some(b'{') => {
                self.i += 1;
                let mut kv = vec![];
                loop {
                    self.ws();
                    if kv.is_empty() && self.b.get(self.i) == Some(&b'}') {
                        self.i += 1;
                        return Ok(Json::Obj(kv));
                    }
                    let k = match self.value()? {
                        Json::Str(k) => k,
                        _ => return self.err("expected a key"),
                    };
                    self.ws();
                    if self.b.get(self.i) != Some(&b':') {
                        return self.err("expected ':'");
                    }
                    self.i += 1;
                    kv.push((k, self.value()?));
                    self.ws();
                    match self.b.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(Json::Obj(kv));
                        }
                        _ => return self.err("expected ',' or '}'"),
                    }
                }
            }
            Some(b'[') => {
                self.i += 1;
                let mut v = vec![];
                loop {
                    self.ws();
                    if v.is_empty() && self.b.get(self.i) == Some(&b']') {
                        self.i += 1;
                        return Ok(Json::Arr(v));
                    }
                    v.push(self.value()?);
                    self.ws();
                    match self.b.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(Json::Arr(v));
                        }
                        _ => return self.err("expected ',' or ']'"),
                    }
                }
            }
            Some(b'"') => {
                self.i += 1;
                let mut s = String::new();
                loop {
                    match self.b.get(self.i) {
                        None => return self.err("unterminated string"),
                        Some(b'"') => {
                            self.i += 1;
                            return Ok(Json::Str(s));
                        }
                        Some(b'\\') => {
                            let c = match self.b.get(self.i + 1) {
                                Some(b'n') => '\n',
                                Some(b't') => '\t',
                                Some(b'r') => '\r',
                                Some(b'b') => '\u{8}',
                                Some(b'f') => '\u{c}',
                                Some(b'u') => {
                                    let hex = std::str::from_utf8(self.b.get(self.i + 2..self.i + 6).unwrap_or(b"")).unwrap_or("");
                                    let c = u32::from_str_radix(hex, 16).ok().and_then(char::from_u32).unwrap_or('\u{fffd}');
                                    self.i += 4;
                                    c
                                }
                                Some(&c) => c as char,
                                None => return self.err("unterminated string"),
                            };
                            s.push(c);
                            self.i += 2;
                        }
                        Some(_) => {
                            let start = self.i;
                            while self.i < self.b.len() && !matches!(self.b[self.i], b'"' | b'\\') {
                                self.i += 1;
                            }
                            s.push_str(std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?);
                        }
                    }
                }
            }
            Some(b't') => self.lit("true", Json::Bool(true)),
            Some(b'f') => self.lit("false", Json::Bool(false)),
            Some(b'n') => self.lit("null", Json::Null),
            Some(_) => {
                let start = self.i;
                while self.i < self.b.len() && matches!(self.b[self.i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                    self.i += 1;
                }
                match std::str::from_utf8(&self.b[start..self.i]).ok().and_then(|t| t.parse::<f64>().ok()) {
                    Some(x) => Ok(Json::Num(x)),
                    None => {
                        self.i = start;
                        self.err("unexpected token")
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_sheet_spec() {
        let v = Json::parse(r#" {"outline_mm": [[0, 0], [10.5, 0], [10.5, -2e1]], "exclude_mm": [], "note": "a \"b\"é", "ok": true, "x": null} "#).unwrap();
        assert_eq!(v.get("outline_mm").unwrap().points().unwrap(), vec![[0.0, 0.0], [10.5, 0.0], [10.5, -20.0]]);
        assert_eq!(v.get("exclude_mm").unwrap().arr().unwrap().len(), 0);
        assert_eq!(v.get("note"), Some(&Json::Str("a \"b\"é".into())));
        assert_eq!(v.get("ok"), Some(&Json::Bool(true)));
        assert!(Json::parse("[1, 2").is_err() && Json::parse("{\"a\" 1}").is_err() && Json::parse("[1] x").is_err());
    }
}
