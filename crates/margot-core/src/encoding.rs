//! Canonical bytes use sorted JSON object keys, input array order and serde_json shortest-roundtrip float formatting.
use serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::fmt;

pub fn canonical(value: &impl serde::Serialize) -> Value {
    let mut canonical = serde_json::to_value(value).expect("serialisable internal identity");
    canonical.sort_all_objects();
    canonical
}
pub fn digest(value: &impl serde::Serialize) -> String {
    let canonical = canonical(value);
    format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&canonical).expect("finite identity"))
    )
}

/// Hash a deterministic serialisation in its declared field order. Stream large cohort
/// and training arrays directly to SHA-256. Callers must provide ordered maps.
pub fn ordered_digest(value: &impl serde::Serialize) -> String {
    let mut hasher = OrderedHasher::new();
    hasher.write_json(value);
    hasher.finish()
}

/// Incremental SHA-256 hasher over canonical JSON bytes so shared immutable prefixes
/// can be hashed once and cloned per outcome with byte-identical digests.
#[derive(Clone)]
pub struct OrderedHasher {
    hash: Sha256,
}

impl Default for OrderedHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl OrderedHasher {
    pub fn new() -> Self {
        Self {
            hash: Sha256::new(),
        }
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.hash.update(bytes);
    }

    pub fn write_json(&mut self, value: &impl serde::Serialize) {
        use std::io::{BufWriter, Write};
        let mut buffer = BufWriter::new(&mut self.hash);
        serde_json::to_writer(&mut buffer, value).expect("serialisable identity");
        buffer.flush().expect("infallible in-memory hash writer");
    }

    pub fn finish(self) -> String {
        format!("{:x}", self.hash.finalize())
    }
}

/// Compute a raw 32-byte SHA-256 digest over a byte slice.
pub fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// Serialise an iterator as a JSON array without collecting a second copy of its rows.
pub fn ordered_sequence<I>(rows: I) -> impl serde::Serialize
where
    I: Iterator + Clone,
    I::Item: serde::Serialize,
{
    struct Sequence<I>(I);
    impl<I: Iterator + Clone> serde::Serialize for Sequence<I>
    where
        I::Item: serde::Serialize,
    {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            serializer.collect_seq(self.0.clone())
        }
    }
    Sequence(rows)
}

pub fn seed(value: &impl serde::Serialize) -> u64 {
    u64::from_str_radix(&digest(value)[..16], 16).expect("SHA-256 prefix")
}

struct Strict;
/// Read a JSON value without discarding duplicate object fields.
pub fn deserialize_unique_json<'de, D: de::Deserializer<'de>>(de: D) -> Result<Value, D::Error> {
    Strict.deserialize(de)
}

impl<'de> DeserializeSeed<'de> for Strict {
    type Value = Value;
    fn deserialize<D: de::Deserializer<'de>>(self, deserializer: D) -> Result<Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}
impl<'de> Visitor<'de> for Strict {
    type Value = Value;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("finite JSON with unique keys")
    }
    fn visit_bool<E: de::Error>(self, v: bool) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_f64<E: de::Error>(self, v: f64) -> Result<Value, E> {
        serde_json::Number::from_f64(v)
            .map(Value::Number)
            .ok_or_else(|| E::custom("non-finite number"))
    }
    fn visit_str<E: de::Error>(self, v: &str) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_string<E: de::Error>(self, v: String) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_unit<E: de::Error>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_none<E: de::Error>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Value, A::Error> {
        let mut out = Vec::new();
        while let Some(v) = a.next_element_seed(Strict)? {
            out.push(v);
        }
        Ok(Value::Array(out))
    }
    fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<Value, A::Error> {
        let mut out = Map::new();
        while let Some(key) = a.next_key::<String>()? {
            if out.contains_key(&key) {
                return Err(de::Error::custom(format!("duplicate key: {key}")));
            }
            out.insert(key, a.next_value_seed(Strict)?);
        }
        Ok(Value::Object(out))
    }
}

pub fn parse(input: &[u8]) -> Result<crate::schema::PlanRequest, String> {
    if input.len() > crate::schema::MAX_INPUT_BYTES {
        return Err("input exceeds 1 MiB metadata limit".into());
    }
    let mut de = serde_json::Deserializer::from_slice(input);
    let value = deserialize_unique_json(&mut de).map_err(|e| e.to_string())?;
    de.end().map_err(|e| e.to_string())?;
    // serde_json can promote an oversized integer literal to a rounded float in
    // open candidate controls. Check integer tokens after JSON syntax validation.
    let mut i = 0;
    while i < input.len() {
        match input[i] {
            b'"' => {
                i += 1;
                while input[i] != b'"' {
                    if input[i] == b'\\' {
                        i += 1;
                    }
                    i += 1;
                }
                i += 1;
            }
            b'-' | b'0'..=b'9' => {
                let start = i;
                while i < input.len()
                    && matches!(input[i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
                {
                    i += 1;
                }
                let raw = std::str::from_utf8(&input[start..i]).expect("JSON number is ASCII");
                if !raw.contains(['.', 'e', 'E'])
                    && raw.parse::<u64>().is_err()
                    && raw.parse::<i64>().is_err()
                {
                    return Err("integer literal exceeds the supported range".into());
                }
            }
            _ => i += 1,
        }
    }
    crate::schema::PlanRequest::deserialize(value).map_err(|e| e.to_string())
}
