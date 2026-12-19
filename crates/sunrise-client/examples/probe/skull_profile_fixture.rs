//! Skull profiles for tools/test_skull_profile_parity.py: reads one JSON case
//! per line (see VanillaSkullProfileOracle) and prints what a player head's
//! block entity keeps of its `profile` NBT, as the oracle prints
//! `getOwnerProfile()`: "null" when `Skull::new` gives the head no skin, else
//! "static" or "dynamic" with the key its `SkullSkin` resolves the head by,
//! the partial profile's id (the fallback skin's key, from
//! `skull_profile_nbt`), then the first `textures` value as its UTF-16 length
//! and first 32 units.
//!
//! usage: skull_profile_fixture INPUT OUTPUT
use serde_json::Value;
use std::fs;
use sunrise_core::nbt::parse_snbt;
use sunrise_level::chunk::block_entity::Skull;
use sunrise_level::profile_lookup::{NameOrId, skull_profile_nbt};
// `UUID.toString`.
use sunrise_protocol::crypto::uuid_string as uuid;

fn case(line: &str) -> Option<String> {
    let case: Value = serde_json::from_str(line).ok()?;
    let (profile, _) = parse_snbt(case["profile"].as_str()?).ok()?;
    // The placed skull's skin, as the renderer reads it.
    let Some(skin) = Skull::new(Some(profile.clone()), None, None).skin else {
        return Some("null".to_owned());
    };
    let kept = skull_profile_nbt(&profile)?;
    let kind = match &skin.dynamic {
        Some(NameOrId::Name(name)) => format!("dynamic name:{name}"),
        Some(NameOrId::Id(id)) => format!("dynamic id:{}", uuid(*id)),
        None => "static".to_owned(),
    };
    let textures = match &kept.textures {
        Some(value) => {
            let units: Vec<u16> = value.encode_utf16().collect();
            let head = String::from_utf16_lossy(&units[..units.len().min(32)]);
            format!("{}:{head}", units.len())
        }
        None => "-".to_owned(),
    };
    Some(format!(
        "{kind} partial={} textures={textures}",
        uuid(kept.id)
    ))
}

pub fn main() -> sunrise_client::Result<()> {
    let args: Vec<String> = crate::args().collect();
    let input = fs::read_to_string(
        args.get(1)
            .ok_or("usage: skull_profile_fixture INPUT OUTPUT")?,
    )?;
    let lines: Vec<String> = input
        .lines()
        .map(|line| case(line).unwrap_or_else(|| "error".to_owned()))
        .collect();
    fs::write(
        args.get(2).ok_or("missing OUTPUT")?,
        lines.join("\n") + "\n",
    )?;
    Ok(())
}
