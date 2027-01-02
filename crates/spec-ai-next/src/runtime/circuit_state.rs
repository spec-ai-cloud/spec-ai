//! Keep numeric network state compact in the monitor's JSON session file.
//! The circuit snapshot contains no prompt, provider settings or tool output.
use base64::{Engine, engine::general_purpose::STANDARD};
use serde::{Deserialize, Deserializer, Serializer, de::Error as _, ser::Error as _};
use spec_ai_neocortex::CircuitSnapshot;

pub(super) fn serialize<S: Serializer>(
    state: &Option<CircuitSnapshot>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    let Some(snapshot) = state else {
        return serializer.serialize_none();
    };
    let json = serde_json::to_vec(snapshot).map_err(S::Error::custom)?;
    let compressed = zstd::bulk::compress(&json, 1).map_err(S::Error::custom)?;
    serializer.serialize_str(&STANDARD.encode(compressed))
}

pub(super) fn deserialize<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<CircuitSnapshot>, D::Error> {
    let Some(value) = Option::<String>::deserialize(deserializer)? else {
        return Ok(None);
    };
    let compressed = STANDARD.decode(value).map_err(D::Error::custom)?;
    let json = zstd::bulk::decompress(&compressed, 32 * 1024 * 1024).map_err(D::Error::custom)?;
    serde_json::from_slice(&json)
        .map(Some)
        .map_err(D::Error::custom)
}
