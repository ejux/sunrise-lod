//! Far terrain from a server's BlueMap: the lowres tiles of the server's web map, fetched over
//! HTTP around the player, fill the far terrain where nothing real or generated reached
//! (`bluemap_feed` hands them to the octree store, which keeps real data first). Off unless the
//! player names the server's map (`SERVERS_FILE`), or turns on auto-detect (`detect`).
//!
//! A lowres tile is a PNG of `(size + 1)` x `2 (size + 1)` pixels: the top half each column's
//! colour, the bottom half its height (green and blue, a signed 16-bit number) and block light
//! (red). Level 1 has a pixel a block; each next level averages `lodFactor` x `lodFactor` pixels
//! into one (`LowresLayer.saveTile`).
//!
//! Ported from the engine's `crates/sunrise-client-render/src/bluemap.rs` and `bluemap_detect.rs`
//! (removed in 172342a and c207659eb3). The tile layout and paths follow BlueMap's own (MIT,
//! Copyright (c) Blue (Lukas Rieger) <https://bluecolored.de> and contributors; see
//! THIRD_PARTY_NOTICES.md): `LowresLayer`, `MapSettingsSerializer` and the web app's
//! `pathFromCoords`, at BlueMap commit `96ae320d1d39`.

use crate::lod::{LodColumn, LodSection, SECTION_SIZE, SOURCE_BLUEMAP, SectionPos};
use std::collections::{HashMap, HashSet};
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant, SystemTime};

/// The player's BlueMap file in the game's `config/` folder: `blueMap:` lines name each server's
/// map, `radius:` how far around the player tiles are downloaded. Kept out of the mod's settings
/// (which a modpack carries): which map the client asks for tiles around the player is the
/// player's to name.
pub const SERVERS_FILE: &str = "distantsunrises-bluemap.txt";

/// Downloaded tiles kept on disk per server, at most.
const DISK_CAP: u64 = 256 << 20;
/// A cached tile older than this is fetched again (and drawn meanwhile).
const MAX_AGE: Duration = Duration::from_secs(3 * 24 * 3600);
/// One request at a time, this far apart at least.
const REQUEST_GAP: Duration = Duration::from_millis(100);
/// After a failed request the server is left alone this long, doubling.
const BACKOFF: Duration = Duration::from_secs(15);
const MAX_BACKOFF: Duration = Duration::from_secs(600);
/// Decoded tiles kept in memory, at most this many bytes of pixels and this many tiles.
const MAX_TILE_BYTES: usize = 192 << 20;
const MAX_TILES: usize = 2048;
const MAX_QUEUE: usize = 4096;
/// How far a column reaches under its lowest neighbour's top: its sides meet theirs, and the
/// edge of the map's data shows no wall down to the void.
pub const SKIRT: i32 = 8;

// ---------------------------------------------------------------------------------------------
// The player's settings.

/// What the player wrote in `SERVERS_FILE`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Settings {
    /// How far around the player tiles are downloaded, in chunks; 0: DS's own render distance.
    pub radius_chunks: u32,
    pub servers: Vec<Server>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Server {
    /// The address as typed to join the server.
    pub address: String,
    pub url: String,
    /// `(level, map id)`: which of the server's maps draws which level; unnamed levels are
    /// guessed from the map ids (`pick_map`).
    pub maps: Vec<(String, String)>,
}

impl Settings {
    /// `SERVERS_FILE`'s text: `blueMap: <server address> <map URL> [<level>=<map id> ...]` lines
    /// and a `radius: <chunks>` (or `<blocks>b`) line; `#` starts a comment.
    pub fn parse(text: &str) -> Self {
        let mut out = Self::default();
        // Notepad's "UTF-8 with BOM" would hide the first line.
        for line in text.trim_start_matches('\u{feff}').lines() {
            let line = line.split('#').next().unwrap_or("");
            let Some((key, value)) = line.split_once(':') else {
                continue;
            };
            match key.trim() {
                "blueMap" => out.servers.extend(Self::parse_server(value)),
                "radius" => {
                    if let Some(r) = parse_radius(value) {
                        out.radius_chunks = r;
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// A `blueMap:` line's value.
    pub fn parse_server(value: &str) -> Option<Server> {
        let mut words = value.split_whitespace();
        let address = words.next()?.to_owned();
        let url = words.next()?.to_owned();
        let maps = words
            .filter_map(|w| w.split_once('='))
            .map(|(level, map)| (level_key(level), map.to_owned()))
            .collect();
        Some(Server { address, url, maps })
    }

    /// The settings of the server at `address`, as typed to join it.
    pub fn server(&self, address: &str) -> Option<&Server> {
        let folder = server_folder(address);
        self.servers
            .iter()
            .find(|s| server_folder(&s.address) == folder)
    }
}

/// `radius:`'s value: chunks, or blocks with a `b` (`2048b`).
pub fn parse_radius(value: &str) -> Option<u32> {
    let value = value.trim().to_ascii_lowercase();
    let blocks = value
        .strip_suffix("blocks")
        .or_else(|| value.strip_suffix('b'));
    let chunks = match blocks {
        Some(blocks) => blocks.trim().parse::<u32>().ok()?.div_ceil(16),
        None => value
            .strip_suffix("chunks")
            .unwrap_or(&value)
            .trim()
            .parse()
            .ok()?,
    };
    Some(chunks.min(4096))
}

/// A folder name for a server address or map id: lowercase, and nothing but `[a-z0-9._-]`
/// (`Play.Example.net:25566` -> `play.example.net_25566`).
pub fn server_folder(address: &str) -> String {
    let name: String = address
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let name = name.trim_matches('.');
    if name.is_empty() {
        "_".to_owned()
    } else {
        name.to_owned()
    }
}

/// `nether` -> `minecraft:the_nether`, `overworld` -> `minecraft:overworld`.
fn level_key(level: &str) -> String {
    match level {
        "nether" => "minecraft:the_nether".into(),
        "end" => "minecraft:the_end".into(),
        _ if level.contains(':') => level.into(),
        _ => format!("minecraft:{level}"),
    }
}

/// The map drawing `level` among the server's map ids: the player's choice, else the first id
/// naming the level's dimension (`world_nether`, `end`...), the overworld's being the first
/// that names neither.
pub fn pick_map(maps: &[String], level: &str, chosen: &[(String, String)]) -> Option<String> {
    if let Some((_, map)) = chosen.iter().find(|(l, _)| *l == level) {
        return Some(map.clone());
    }
    let named = |m: &&String, word: &str| m.to_ascii_lowercase().contains(word);
    match level {
        "minecraft:the_nether" => maps.iter().find(|m| named(m, "nether")),
        "minecraft:the_end" => maps.iter().find(|m| named(m, "end")),
        "minecraft:overworld" => maps
            .iter()
            .find(|m| !named(m, "nether") && !named(m, "end")),
        _ => None,
    }
    .cloned()
}

/// `https://map.example.net/#world:0:64:0...` -> `https://map.example.net`.
pub fn base_url(url: &str) -> String {
    let url = url.trim();
    let url = url.split(['#', '?']).next().unwrap_or(url);
    let url = url.strip_suffix("index.html").unwrap_or(url);
    url.trim_end_matches('/').to_owned()
}

// ---------------------------------------------------------------------------------------------
// Auto-detect (opt-in): a few likely web addresses of the server's map.

pub mod detect {
    use super::*;

    /// The answer kept per server, beside its tiles.
    pub const FILE: &str = "detected.txt";
    /// A server found without a map is asked again after this long.
    pub const RETRY_NONE: Duration = Duration::from_secs(24 * 3600);
    /// A map found is checked again (its address first) after this long.
    pub const RETRY_FOUND: Duration = Duration::from_secs(7 * 24 * 3600);
    /// Each probe gets this long, connecting included.
    pub const TIMEOUT: Duration = Duration::from_secs(4);
    /// Probes start this far apart at least.
    pub const GAP: Duration = Duration::from_millis(500);

    /// Where a level's BlueMap comes from.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum Source {
        /// The player's `blueMap:` line, or a map found before.
        Url {
            url: String,
            maps: Vec<(String, String)>,
        },
        /// To be looked for at these addresses, in order.
        Detect(Vec<String>),
    }

    /// What the server at `address` draws far terrain from, its BlueMap folder being `dir`:
    /// `None` when the player named no map and either auto-detect is off or the server was found
    /// without one recently. A `blueMap:` line always wins.
    pub fn source(
        settings: &Settings,
        auto_detect: bool,
        address: &str,
        dir: &Path,
        now: SystemTime,
    ) -> Option<Source> {
        if let Some(server) = settings.server(address) {
            return Some(Source::Url {
                url: server.url.clone(),
                maps: server.maps.clone(),
            });
        }
        if !auto_detect {
            return None;
        }
        let mut probes = Vec::new();
        // Only an address this server's would be looked for at: a remembered one from
        // elsewhere (a copied folder) names someone else's.
        let ours = candidates(address);
        match remembered(dir, now) {
            Remembered::Found(url) | Remembered::Stale(Some(url)) if !ours.contains(&url) => {}
            Remembered::Found(url) => {
                return Some(Source::Url {
                    url,
                    maps: Vec::new(),
                });
            }
            Remembered::Nothing => return None,
            Remembered::Stale(Some(url)) => probes.push(url),
            Remembered::Stale(None) => {}
        }
        for candidate in ours {
            if !probes.contains(&candidate) {
                probes.push(candidate);
            }
        }
        (!probes.is_empty()).then_some(Source::Detect(probes))
    }

    /// The first labels a game server's host name takes beside its site's.
    const GAME_LABELS: &[&str] = &["play", "mc", "minecraft", "mine", "join", "server"];

    /// Domains whose names belong to many customers (dynamic DNS, server hosts): `map.` of them
    /// is someone else's.
    const SHARED: &[&str] = &[
        "aternos.me",
        "ddns.net",
        "duckdns.org",
        "hopto.org",
        "minehut.gg",
        "no-ip.org",
        "playit.gg",
        "serveminecraft.net",
        "zapto.org",
    ];

    /// The web addresses a server's BlueMap likely answers at: BlueMap's own web server (port
    /// 8100), the server's host, and its `map.` subdomain, also under the parent domain of a
    /// `play.`/`mc.` style host (`GAME_LABELS`).
    pub fn candidates(address: &str) -> Vec<String> {
        let address = address.trim().to_ascii_lowercase();
        let host = if let Some(rest) = address.strip_prefix('[') {
            rest.split(']').next().unwrap_or(rest)
        } else if address.matches(':').count() > 1 {
            &address[..]
        } else {
            address.split(':').next().unwrap_or(&address)
        };
        let host = host.trim_end_matches('.');
        if host.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        if let Ok(ip) = host.parse::<IpAddr>() {
            // Certificates are for names: plain HTTP only.
            let host = match ip {
                IpAddr::V6(_) => format!("[{host}]"),
                IpAddr::V4(_) => host.to_owned(),
            };
            out.push(format!("http://{host}:8100"));
            out.push(format!("http://{host}"));
            return out;
        }
        if !host
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-')
        {
            return Vec::new();
        }
        out.push(format!("http://{host}:8100"));
        let labels = host.split('.').count();
        let map = |host: &str| (!host.starts_with("map.")).then(|| format!("map.{host}"));
        if labels >= 2
            && let Some(map) = map(host)
        {
            out.push(format!("https://{map}"));
        }
        out.push(format!("https://{host}"));
        if labels >= 2
            && let Some(map) = map(host)
        {
            out.push(format!("http://{map}"));
        }
        out.push(format!("http://{host}"));
        // `play.example.net` -> `map.example.net`, only for a game server's usual names: the
        // parent of `name.hosting.example` is another party's.
        if labels >= 3
            && let Some((first, parent)) = host.split_once('.')
            && GAME_LABELS.contains(&first)
            && !SHARED.contains(&parent)
            && let Some(map) = map(parent)
        {
            out.push(format!("https://{map}"));
            out.push(format!("http://{map}"));
        }
        let mut seen = Vec::new();
        out.retain(|url| {
            let new = !seen.contains(url);
            seen.push(url.clone());
            new
        });
        out
    }

    /// Whether `json` is a BlueMap web app's `settings.json`: a list of map ids and where their
    /// data lies, not any page a web server returns.
    pub fn is_web_app_settings(json: &[u8]) -> bool {
        let Ok(v) = serde_json::from_slice::<serde_json::Value>(json) else {
            return false;
        };
        let maps = v.get("maps").and_then(|m| m.as_array());
        maps.is_some_and(|maps| !maps.is_empty() && maps.iter().all(|m| m.is_string()))
            && v.get("mapDataRoot").is_some_and(|r| r.is_string())
    }

    /// What an earlier look found.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum Remembered {
        Found(String),
        /// Nothing, recently.
        Nothing,
        /// Never looked, or long enough ago to look again (first at the map found then, if any).
        Stale(Option<String>),
    }

    pub fn remembered(dir: &Path, now: SystemTime) -> Remembered {
        let Ok(text) = std::fs::read_to_string(dir.join(FILE)) else {
            return Remembered::Stale(None);
        };
        let mut words = text.split_whitespace();
        let (kind, at) = (words.next(), words.next().and_then(|t| t.parse().ok()));
        let Some(at) = at.map(|secs| SystemTime::UNIX_EPOCH + Duration::from_secs(secs)) else {
            return Remembered::Stale(None);
        };
        // A time ahead of the clock (a clock set wrong, a copied file) is stale.
        let Ok(age) = now.duration_since(at) else {
            return Remembered::Stale(None);
        };
        match (kind, words.next()) {
            (Some("found"), Some(url)) if age < RETRY_FOUND => Remembered::Found(url.to_owned()),
            (Some("found"), Some(url)) => Remembered::Stale(Some(url.to_owned())),
            (Some("none"), _) if age < RETRY_NONE => Remembered::Nothing,
            _ => Remembered::Stale(None),
        }
    }

    /// Keeps what a look found (`None`: no map).
    pub fn remember(dir: &Path, found: Option<&str>, now: SystemTime) {
        let secs = now
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let text = match found {
            Some(url) => format!("found {secs} {url}\n"),
            None => format!("none {secs}\n"),
        };
        let _ = std::fs::create_dir_all(dir);
        let _ = std::fs::write(dir.join(FILE), text);
    }
}

// ---------------------------------------------------------------------------------------------
// The map's files.

/// The web app's `settings.json`: the map ids and where their data lies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Root {
    pub maps: Vec<String>,
    pub data_root: String,
}

impl Root {
    pub fn parse(json: &[u8]) -> Option<Self> {
        let v: serde_json::Value = serde_json::from_slice(json).ok()?;
        let maps = v
            .get("maps")?
            .as_array()?
            .iter()
            .filter_map(|m| m.as_str().map(str::to_owned))
            .collect();
        let data_root = v
            .get("mapDataRoot")
            .and_then(|r| r.as_str())
            .unwrap_or("maps")
            .trim_matches('/')
            .to_owned();
        Some(Self { maps, data_root })
    }
}

/// A map's `settings.json`, its lowres part (`MapSettingsSerializer`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lowres {
    pub tile: [i32; 2],
    pub factor: i32,
    pub levels: u8,
}

impl Lowres {
    pub fn parse(json: &[u8]) -> Option<Self> {
        let v: serde_json::Value = serde_json::from_slice(json).ok()?;
        let lowres = v.get("lowres")?;
        let size = lowres.get("tileSize").and_then(|s| s.as_array());
        let axis = |i: usize| {
            size.and_then(|s| s.get(i)?.as_i64()).map_or(Some(32), |n| {
                i32::try_from(n).ok().filter(|n| (1..=1024).contains(n))
            })
        };
        let factor = lowres
            .get("lodFactor")
            .and_then(|f| f.as_i64())
            .unwrap_or(5);
        let levels = lowres.get("lodCount").and_then(|c| c.as_i64()).unwrap_or(3);
        let lowres = Self {
            tile: [axis(0)?, axis(1)?],
            factor: i32::try_from(factor)
                .ok()
                .filter(|f| (2..=64).contains(f))?,
            levels: u8::try_from(levels).ok().filter(|c| (1..=8).contains(c))?,
        };
        // A tile packs `factor` of the level below on each axis: smaller ones have no pixel for
        // each, and the coarsest must span the world, no more (block coordinates stay far from
        // overflowing).
        let coarsest = lowres.factor.checked_pow(u32::from(lowres.levels) - 1)?;
        lowres
            .tile
            .iter()
            .all(|&size| {
                size >= lowres.factor && size.checked_mul(coarsest).is_some_and(|b| b <= 1 << 26)
            })
            .then_some(lowres)
    }

    /// How many decoded tiles fit `MAX_TILE_BYTES`.
    fn tiles_in_memory(&self) -> usize {
        let pixels = (self.tile[0] as usize + 1) * (self.tile[1] as usize + 1);
        (MAX_TILE_BYTES / (pixels * std::mem::size_of::<Pixel>())).max(16)
    }

    /// Blocks a pixel of `level` (1 = finest) spans, about.
    pub fn scale(&self, level: u8) -> i32 {
        self.factor.saturating_pow(u32::from(level) - 1)
    }

    /// The coarsest level whose pixels are no wider than `width` blocks.
    pub fn level_for(&self, width: i32) -> u8 {
        (1..=self.levels)
            .rev()
            .find(|&l| self.scale(l) <= width)
            .unwrap_or(1)
    }

    /// The tile of `level` holding block coordinate `block` on one axis, and its pixel. Each
    /// level packs `factor` tiles of the one below into one, `size / factor` pixels a tile
    /// (`LowresLayer.saveTile`): a pixel past those (`size % factor` of them) is drawn with the
    /// last.
    pub fn locate(&self, axis: usize, level: u8, block: i32) -> (i32, usize) {
        let size = self.tile[axis];
        let groups = (size / self.factor).max(1);
        let (mut tile, mut pixel) = (block.div_euclid(size), block.rem_euclid(size));
        for _ in 1..level {
            let group = (pixel / self.factor).min(groups - 1);
            pixel = tile.rem_euclid(self.factor) * groups + group;
            tile = tile.div_euclid(self.factor);
        }
        (tile, pixel as usize)
    }

    /// The blocks of one axis a tile of `level` covers, `[min, max)`.
    pub fn span(&self, axis: usize, level: u8, tile: i32) -> (i32, i32) {
        let blocks = self.tile[axis].saturating_mul(self.scale(level));
        (
            tile.saturating_mul(blocks),
            (tile + 1).saturating_mul(blocks),
        )
    }
}

/// `pathFromCoords`: `(12, -3)` -> `x1/2/z-3`.
pub fn tile_path(x: i32, z: i32) -> String {
    let digits = |n: i32| {
        let mut out = String::new();
        if n < 0 {
            out.push('-');
        }
        for c in n.unsigned_abs().to_string().chars() {
            out.push(c);
            out.push('/');
        }
        out
    };
    let mut path = format!("x{}z{}", digits(x), digits(z));
    path.pop();
    path
}

/// The server path of a lowres tile.
pub fn tile_url_path(data_root: &str, map: &str, level: u8, x: i32, z: i32) -> String {
    format!("{data_root}/{map}/tiles/{level}/{}.png", tile_path(x, z))
}

/// One column of a lowres tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pixel {
    /// ARGB, straight alpha; 0 alpha: nothing was rendered there.
    pub color: u32,
    /// The highest block BlueMap drew.
    pub height: i16,
    pub block_light: u8,
}

impl Pixel {
    pub const fn rendered(self) -> bool {
        self.color >> 24 != 0
    }
    pub const fn rgb(self) -> [u8; 3] {
        [
            (self.color >> 16) as u8,
            (self.color >> 8) as u8,
            self.color as u8,
        ]
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Tile {
    width: usize,
    pixels: Vec<Pixel>,
}

impl Tile {
    pub fn pixel(&self, x: usize, z: usize) -> Pixel {
        self.pixels[z * self.width + x]
    }
}

/// A lowres tile's PNG, `None` if it isn't one of `lowres`'s size.
pub fn decode_tile(bytes: &[u8], lowres: &Lowres) -> Option<Tile> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().ok()?;
    let (width, height) = (lowres.tile[0] as usize + 1, lowres.tile[1] as usize + 1);
    let info = reader.info();
    if info.width as usize != width || info.height as usize != height * 2 {
        return None;
    }
    let mut buf = vec![0; reader.output_buffer_size()?];
    let frame = reader.next_frame(&mut buf).ok()?;
    let channels = frame.color_type.samples();
    let rgba = |i: usize| -> [u8; 4] {
        let p = &buf[i * channels..(i + 1) * channels];
        match channels {
            4 => [p[0], p[1], p[2], p[3]],
            3 => [p[0], p[1], p[2], 255],
            2 => [p[0], p[0], p[0], p[1]],
            _ => [p[0], p[0], p[0], 255],
        }
    };
    let pixels = (0..width * height)
        .map(|i| {
            let [r, g, b, a] = rgba(i);
            let [light, hi, lo, _] = rgba(i + width * height);
            Pixel {
                color: u32::from_be_bytes([a, r, g, b]),
                // No world reaches past +-2048 blocks (`DimensionType`).
                height: i16::from_be_bytes([hi, lo]).clamp(-2048, 2047),
                block_light: light,
            }
        })
        .collect();
    Some(Tile { width, pixels })
}

// ---------------------------------------------------------------------------------------------
// Pixels as far-terrain columns.

/// A block BlueMap colours are matched against: its colour as DS draws it in `biome`.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub block: &'static str,
    pub biome: &'static str,
    pub rgb: [u8; 3],
    pub water: bool,
}

/// Natural and common building blocks.
const BLOCKS: &[&str] = &[
    "minecraft:stone",
    "minecraft:deepslate",
    "minecraft:dirt",
    "minecraft:podzol",
    "minecraft:mycelium",
    "minecraft:sand",
    "minecraft:red_sand",
    "minecraft:gravel",
    "minecraft:clay",
    "minecraft:snow_block",
    "minecraft:ice",
    "minecraft:terracotta",
    "minecraft:orange_terracotta",
    "minecraft:white_terracotta",
    "minecraft:moss_block",
    "minecraft:mud",
    "minecraft:netherrack",
    "minecraft:crimson_nylium",
    "minecraft:warped_nylium",
    "minecraft:soul_sand",
    "minecraft:basalt",
    "minecraft:blackstone",
    "minecraft:end_stone",
    "minecraft:obsidian",
    "minecraft:lava",
    "minecraft:oak_planks",
    "minecraft:spruce_planks",
    "minecraft:bricks",
    "minecraft:smooth_stone",
    "minecraft:quartz_block",
];
/// Biomes whose grass, leaves and water span the usual tints.
const BIOMES: &[&str] = &[
    "minecraft:plains",
    "minecraft:forest",
    "minecraft:dark_forest",
    "minecraft:jungle",
    "minecraft:savanna",
    "minecraft:badlands",
    "minecraft:taiga",
    "minecraft:snowy_plains",
    "minecraft:swamp",
    "minecraft:warm_ocean",
    "minecraft:cold_ocean",
];
/// The floor under BlueMap water (its depth isn't in the tile).
pub const WATER_FLOOR: &str = "minecraft:sand";
/// Blocks of water drawn over the floor.
const WATER_DEPTH: i32 = 3;

/// The colours BlueMap pixels are matched against (nearest wins).
pub struct Palette {
    pub candidates: Vec<Candidate>,
    matches: Mutex<HashMap<[u8; 3], usize>>,
}

impl Default for Palette {
    fn default() -> Self {
        Self::new()
    }
}

impl Palette {
    pub fn new() -> Self {
        use crate::colors::{block_color, water_surface_color};
        let mut candidates: Vec<Candidate> = BLOCKS
            .iter()
            .map(|&block| Candidate {
                block,
                biome: "minecraft:plains",
                rgb: block_color(block, "minecraft:plains", 0),
                water: false,
            })
            .collect();
        for &biome in BIOMES {
            for (block, water) in [
                ("minecraft:grass_block", false),
                ("minecraft:oak_leaves", false),
                ("minecraft:water", true),
            ] {
                let rgb = if water {
                    water_surface_color(biome, 0)
                } else {
                    block_color(block, biome, 0)
                };
                if !candidates.iter().any(|c| c.rgb == rgb && c.water == water) {
                    candidates.push(Candidate {
                        block,
                        biome,
                        rgb,
                        water,
                    });
                }
            }
        }
        Self {
            candidates,
            matches: Mutex::default(),
        }
    }

    /// The candidate nearest `rgb`, its index.
    pub fn nearest(&self, rgb: [u8; 3]) -> usize {
        let mut matches = self.matches.lock().unwrap_or_else(|e| e.into_inner());
        if matches.len() > 1 << 16 {
            matches.clear();
        }
        *matches.entry(rgb).or_insert_with(|| {
            let want = rgb.map(f32::from);
            let distance = |c: &Candidate| {
                // Weighted towards green, as the eye is (a "redmean"-ish norm).
                let d = [0, 1, 2].map(|i| f32::from(c.rgb[i]) - want[i]);
                2.0 * d[0] * d[0] + 4.0 * d[1] * d[1] + 3.0 * d[2] * d[2]
            };
            (0..self.candidates.len())
                .min_by(|&a, &b| {
                    distance(&self.candidates[a]).total_cmp(&distance(&self.candidates[b]))
                })
                .unwrap_or(0)
        })
    }

    /// A pixel as a far-terrain column: BlueMap's colour on top at its height, down to `SKIRT`
    /// under `low` (the lowest top of it and its neighbours: its sides meet theirs, and the map's
    /// edge shows no wall); water over a sand floor where the colour is nearest water.
    pub fn column(&self, pixel: Pixel, low: i32) -> LodColumn {
        if !pixel.rendered() {
            return LodColumn::EMPTY;
        }
        let candidate = &self.candidates[self.nearest(pixel.rgb())];
        let top = i32::from(pixel.height) + 1;
        let bottom = low.min(top) - SKIRT;
        let block_light = pixel.block_light.min(15);
        let column = if candidate.water {
            let floor = top - WATER_DEPTH;
            LodColumn::from_solid_and_fluid(
                floor,
                bottom.min(floor - 1),
                crate::colors::block_color(WATER_FLOOR, candidate.biome, 0),
                Some(top),
                pixel.rgb(),
                15 - WATER_DEPTH as u8,
                block_light,
                SOURCE_BLUEMAP,
            )
            .with_fluid_light(15, block_light)
            .with_material(crate::colors::classify_dh_material(WATER_FLOOR))
        } else {
            LodColumn::from_solid_and_fluid(
                top,
                bottom,
                pixel.rgb(),
                None,
                [0; 3],
                15,
                block_light,
                SOURCE_BLUEMAP,
            )
            .with_material(crate::colors::classify_dh_material(candidate.block))
        };
        column
    }
}

// ---------------------------------------------------------------------------------------------
// The map: tiles from memory, the disk cache or the server.

/// What a lookup found: data, data on its way, or nothing to wait for.
#[derive(Clone, Debug, PartialEq)]
pub enum Found<T> {
    Ready(T),
    Waiting,
    Absent,
}

type Key = (u8, i32, i32);

/// The level's map: its id, its folder on the server and its lowres layout.
#[derive(Clone, Debug, PartialEq, Eq)]
struct MapInfo {
    id: String,
    root: String,
    lowres: Lowres,
}

enum Slot {
    Ready(Arc<Tile>),
    Missing,
    Waiting,
    /// Not cached, and out of reach or the server down when looked up: wanted when that changes
    /// (`State::reach`); coarser levels stand in meanwhile (`BlueMap::pixel_or_coarser`).
    Unreached,
}

impl Slot {
    fn found(&self) -> Found<Arc<Tile>> {
        match self {
            Slot::Ready(tile) => Found::Ready(tile.clone()),
            Slot::Missing | Slot::Unreached => Found::Absent,
            Slot::Waiting => Found::Waiting,
        }
    }
}

/// What the map knows of the server, and what it wants from it.
#[derive(Default)]
struct State {
    map: Option<Arc<MapInfo>>,
    /// The map's web address; `None` while it is looked for (`detect`).
    base: Option<String>,
    tiles: HashMap<Key, Slot>,
    queue: HashSet<Key>,
    center: Option<[i32; 2]>,
    /// Where `center` was when the tiles come into reach were last wanted.
    anchor: Option<[i32; 2]>,
    /// The server failed the last request: nothing waits for it until then.
    offline_until: Option<Instant>,
    /// Block areas `[x0, z0, x1, z1)` whose data arrived (`take_changed`).
    changed: Vec<[i32; 4]>,
}

/// Past the world border (30 million blocks), with room to spare.
const WORLD: i32 = 1 << 26;

impl State {
    fn announce(&mut self, area: [i32; 4]) {
        if self.changed.len() >= 256 {
            let all = self.changed.drain(..).fold(area, |a, b| {
                [
                    a[0].min(b[0]),
                    a[1].min(b[1]),
                    a[2].max(b[2]),
                    a[3].max(b[3]),
                ]
            });
            self.changed.push(all);
        } else {
            self.changed.push(area);
        }
    }

    fn announce_all(&mut self) {
        self.announce([-WORLD, -WORLD, WORLD, WORLD]);
    }

    /// How far a tile is from the player, squared, if in reach.
    fn near(&self, lowres: &Lowres, key: Key, radius: i32) -> Option<i64> {
        let [x, z] = self.center?;
        let (x0, x1) = lowres.span(0, key.0, key.1);
        let (z0, z1) = lowres.span(1, key.0, key.2);
        let dx = (x0 - x).max(x - x1).max(0);
        let dz = (z0 - z).max(z - z1).max(0);
        (dx.max(dz) <= radius).then(|| i64::from(dx).pow(2) + i64::from(dz).pow(2))
    }

    fn online(&self) -> bool {
        self.offline_until.is_none_or(|t| t <= Instant::now())
    }

    /// Wants `key` from the server, if it can: else it is `Unreached`.
    fn want(&mut self, key: Key, wake: &Condvar) -> bool {
        let queued = self.queue.len() < MAX_QUEUE || self.queue.contains(&key);
        if queued {
            self.queue.insert(key);
            wake.notify_one();
        }
        self.tiles.insert(
            key,
            if queued {
                Slot::Waiting
            } else {
                Slot::Unreached
            },
        );
        queued
    }

    /// Wants the `Unreached` tiles now in reach, the server answering.
    fn reach(&mut self, radius: i32, wake: &Condvar) {
        let Some(map) = self.map.clone().filter(|_| self.online()) else {
            return;
        };
        let reached: Vec<Key> = self
            .tiles
            .iter()
            .filter(|(key, slot)| {
                matches!(slot, Slot::Unreached) && self.near(&map.lowres, **key, radius).is_some()
            })
            .map(|(key, _)| *key)
            .collect();
        for key in reached {
            if !self.want(key, wake) {
                break;
            }
        }
    }
}

struct Inner {
    /// Where to look for the map when its address is unknown (`detect`).
    probes: Vec<String>,
    level: String,
    chosen: Vec<(String, String)>,
    dir: PathBuf,
    radius: i32,
    palette: Palette,
    state: Mutex<State>,
    wake: Condvar,
}

/// One level's BlueMap: tiles are read from the disk cache by lookups and downloaded on a worker
/// thread of its own (`start`).
pub struct BlueMap {
    inner: Arc<Inner>,
}

/// The tile a lookup used last (a section's pixels mostly share one).
type Last = Option<(Key, Option<Arc<Tile>>)>;

impl BlueMap {
    /// The map of `level` from `source`, its tiles cached in `dir`; nothing is downloaded until
    /// `start`.
    pub fn new(source: detect::Source, level: &str, dir: PathBuf, radius_blocks: i32) -> Self {
        let (base, probes, chosen) = match source {
            detect::Source::Url { url, maps } => (Some(base_url(&url)), Vec::new(), maps),
            detect::Source::Detect(probes) => (
                None,
                probes.iter().map(|p| base_url(p)).collect(),
                Vec::new(),
            ),
        };
        let inner = Arc::new(Inner {
            probes,
            level: level.into(),
            chosen,
            dir,
            radius: radius_blocks,
            palette: Palette::new(),
            state: Mutex::default(),
            wake: Condvar::new(),
        });
        {
            let mut state = inner.state.lock().unwrap();
            state.base = base;
            // A map being looked for draws nothing cached until it is found again.
            if state.base.is_some() {
                state.map = inner
                    .map_info(|_, name| std::fs::read(inner.dir.join(name)).ok())
                    .map(Arc::new);
            }
        }
        Self { inner }
    }

    /// Downloads what lookups want, on a thread that ends with the map.
    pub fn start(&self) {
        let inner = Arc::downgrade(&self.inner);
        let spawned = std::thread::Builder::new()
            .name("ds-bluemap".into())
            .spawn(move || fetch(inner));
        if let Err(e) = spawned {
            log::warn!("distantsunrises: BlueMap worker: {e}");
        }
    }

    pub fn palette(&self) -> &Palette {
        &self.inner.palette
    }

    /// The player's block position: tiles are downloaded around it. Called every tick: it only
    /// wants the tiles come into reach, once the player has moved a step.
    pub fn set_center(&self, x: i32, z: i32) {
        let mut state = self.inner.state.lock().unwrap();
        state.center = Some([x, z]);
        let step = (self.inner.radius / 4).max(64);
        let moved = state
            .anchor
            .is_none_or(|[ax, az]| (x - ax).abs() >= step || (z - az).abs() >= step);
        if moved {
            state.anchor = Some([x, z]);
            state.reach(self.inner.radius, &self.inner.wake);
        }
    }

    /// Block areas `[x0, z0, x1, z1)` whose data arrived since the last call.
    pub fn take_changed(&self) -> Vec<[i32; 4]> {
        std::mem::take(&mut self.inner.state.lock().unwrap().changed)
    }

    /// A 2D section's columns from the coarsest lowres level fine enough for its cells (coarser
    /// levels standing in where that one is out of reach), each sampled at its cell's middle.
    /// `Waiting`: a tile it needs is on its way; `Absent`: the map has nothing there.
    pub fn section(&self, pos: SectionPos) -> Found<LodSection> {
        let Some(map) = self.inner.state.lock().unwrap().map.clone() else {
            return Found::Absent;
        };
        let size = pos.cell_size();
        let level = map.lowres.level_for(size);
        let (ox, oz) = pos.block_origin();
        // The section's cells and a ring around (their tops bound its depth).
        const SIDE: usize = SECTION_SIZE + 2;
        let mut ring = vec![None; SIDE * SIDE];
        let mut last = None;
        let mut any = false;
        for (i, slot) in ring.iter_mut().enumerate() {
            let (dx, dz) = ((i % SIDE) as i32 - 1, (i / SIDE) as i32 - 1);
            let inside =
                (0..SECTION_SIZE as i32).contains(&dx) && (0..SECTION_SIZE as i32).contains(&dz);
            let (x, z) = (ox + dx * size + size / 2, oz + dz * size + size / 2);
            match self.pixel_or_coarser(&map, &mut last, level, x, z) {
                Found::Ready(pixel) if pixel.rendered() => {
                    *slot = Some(pixel);
                    any |= inside;
                }
                // A neighbour on its way only bounds the depth when here.
                Found::Waiting if inside => return Found::Waiting,
                _ => {}
            }
        }
        if !any {
            return Found::Absent;
        }
        let top = |i: usize| ring[i].map(|p| i32::from(p.height) + 1);
        let mut columns = vec![LodColumn::EMPTY; SECTION_SIZE * SECTION_SIZE];
        for (i, column) in columns.iter_mut().enumerate() {
            let at = (i / SECTION_SIZE + 1) * SIDE + i % SECTION_SIZE + 1;
            let Some(pixel) = ring[at] else { continue };
            let low = [at - 1, at + 1, at - SIDE, at + SIDE]
                .into_iter()
                .filter_map(top)
                .fold(i32::from(pixel.height) + 1, i32::min);
            *column = self.inner.palette.column(pixel, low);
        }
        Found::Ready(LodSection::from_columns(pos, columns))
    }

    /// Block (x, z)'s pixel of `level`, else of the coarser levels where that one's tile is out
    /// of reach.
    fn pixel_or_coarser(
        &self,
        map: &MapInfo,
        last: &mut Last,
        level: u8,
        x: i32,
        z: i32,
    ) -> Found<Pixel> {
        for level in level..=map.lowres.levels {
            match self.inner.pixel(map, last, level, x, z) {
                Found::Absent if self.inner.unreached(map, level, x, z) => continue,
                found => return found,
            }
        }
        Found::Absent
    }
}

impl Inner {
    /// The level's map from settings files, cached or downloaded: `get` takes a file's path on
    /// the server and its name in the cache (the server's names never pick a path here).
    fn map_info(&self, mut get: impl FnMut(&str, &str) -> Option<Vec<u8>>) -> Option<MapInfo> {
        let root = Root::parse(&get("settings.json", "settings.json")?)?;
        let id = pick_map(&root.maps, &self.level, &self.chosen)?;
        let lowres = Lowres::parse(&get(
            &format!("{}/{id}/settings.json", root.data_root),
            &format!("{}.json", server_folder(&id)),
        )?)?;
        Some(MapInfo {
            id,
            root: root.data_root,
            lowres,
        })
    }

    fn tile_file(&self, map: &MapInfo, (level, x, z): Key) -> PathBuf {
        tile_file(&self.dir, &map.id, (level, x, z))
    }

    /// Whether block (x, z)'s tile of `level` is out of reach (`Slot::Unreached`).
    fn unreached(&self, map: &MapInfo, level: u8, x: i32, z: i32) -> bool {
        let (tx, _) = map.lowres.locate(0, level, x);
        let (tz, _) = map.lowres.locate(1, level, z);
        matches!(
            self.state.lock().unwrap().tiles.get(&(level, tx, tz)),
            Some(Slot::Unreached)
        )
    }

    fn pixel(&self, map: &MapInfo, last: &mut Last, level: u8, x: i32, z: i32) -> Found<Pixel> {
        let level = level.min(map.lowres.levels);
        let (tx, px) = map.lowres.locate(0, level, x);
        let (tz, pz) = map.lowres.locate(1, level, z);
        let key = (level, tx, tz);
        let tile = match last {
            Some((k, tile)) if *k == key => tile.clone(),
            _ => {
                let tile = match self.tile(map, key) {
                    Found::Ready(tile) => Some(tile),
                    Found::Waiting => return Found::Waiting,
                    Found::Absent => None,
                };
                *last = Some((key, tile.clone()));
                tile
            }
        };
        tile.map_or(Found::Absent, |t| Found::Ready(t.pixel(px, pz)))
    }

    /// A tile from memory, else the disk cache, else wanted from the server when it is in reach.
    fn tile(&self, map: &MapInfo, key: Key) -> Found<Arc<Tile>> {
        // Tiles are of the map in `state`: a lookup of an older one (new settings came
        // meanwhile) would read them with the wrong layout.
        let current = |state: &State| state.map.as_deref().is_some_and(|now| now == map);
        {
            let state = self.state.lock().unwrap();
            if !current(&state) {
                return Found::Absent;
            }
            if let Some(slot) = state.tiles.get(&key) {
                return slot.found();
            }
        }
        let cached = read_cached(&self.tile_file(map, key), &map.lowres);
        let mut state = self.state.lock().unwrap();
        if !current(&state) {
            return Found::Absent;
        }
        // Another thread, or the download, put it in meanwhile: theirs.
        if let Some(slot) = state.tiles.get(&key) {
            return slot.found();
        }
        let ready = state
            .tiles
            .values()
            .filter(|slot| matches!(slot, Slot::Ready(_)))
            .count();
        if state.tiles.len() >= MAX_TILES || ready >= map.lowres.tiles_in_memory() {
            state
                .tiles
                .retain(|_, slot| matches!(slot, Slot::Waiting | Slot::Unreached));
            if state.tiles.len() >= MAX_TILES {
                state.tiles.retain(|_, slot| matches!(slot, Slot::Waiting));
            }
        }
        let reachable = state.near(&map.lowres, key, self.radius).is_some() && state.online();
        match cached {
            Some((tile, fresh)) => {
                if !fresh && reachable && state.queue.len() < MAX_QUEUE && state.queue.insert(key) {
                    self.wake.notify_one();
                }
                let tile = tile.map(Arc::new);
                let slot = tile.clone().map_or(Slot::Missing, Slot::Ready);
                state.tiles.insert(key, slot);
                tile.map_or(Found::Absent, Found::Ready)
            }
            None if reachable && state.want(key, &self.wake) => Found::Waiting,
            None => {
                state.tiles.insert(key, Slot::Unreached);
                Found::Absent
            }
        }
    }
}

/// Where a tile is cached: `<dir>/<map>/<level>/<x>_<z>.png` (`.none`: the server has none).
pub fn tile_file(dir: &Path, map: &str, (level, x, z): (u8, i32, i32)) -> PathBuf {
    dir.join(server_folder(map))
        .join(level.to_string())
        .join(format!("{x}_{z}"))
}

/// Writes a file whole or not at all: a crash or a full disk mid-write leaves the old one (or
/// none), never half a tile.
fn write_whole(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut part = path.as_os_str().to_owned();
    part.push(".part");
    std::fs::write(&part, bytes)?;
    std::fs::rename(&part, path)
}

/// A cached tile (`None` inside: the server has none there) and whether it is fresh; `None`:
/// not cached.
fn read_cached(file: &Path, lowres: &Lowres) -> Option<(Option<Tile>, bool)> {
    let fresh = |path: &Path| {
        std::fs::metadata(path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| SystemTime::now().duration_since(t).ok())
            .is_some_and(|age| age < MAX_AGE)
    };
    // One that doesn't decode (cut short, or of an older `tileSize`) is fetched again: the
    // worker keeps only those that do.
    let png = file.with_extension("png");
    if let Ok(bytes) = std::fs::read(&png) {
        return decode_tile(&bytes, lowres).map(|tile| (Some(tile), fresh(&png)));
    }
    let none = file.with_extension("none");
    none.exists().then(|| (None, fresh(&none)))
}

// ---------------------------------------------------------------------------------------------
// The download worker.

struct Worker {
    agent: ureq::Agent,
    backoff: Duration,
    /// Bytes in the disk cache, counted on the first download.
    disk: Option<u64>,
    /// The settings were fetched on this visit.
    settings: bool,
    /// Candidates tried while looking for the map.
    probed: usize,
    /// Nothing more to do: no map was found.
    done: bool,
}

/// The download worker: the map's address first if it is looked for, then its settings, then
/// the wanted tile nearest the player, one request at a time. A failure leaves the server alone
/// for a while, and lookups stop waiting for it meanwhile.
fn fetch(inner: Weak<Inner>) {
    let mut worker = Worker {
        agent: ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(10))
            .user_agent(&format!(
                "Sunrise-DistantSunrises/{}",
                env!("CARGO_PKG_VERSION")
            ))
            .build(),
        backoff: BACKOFF,
        disk: None,
        settings: false,
        probed: 0,
        done: false,
    };
    while !worker.done {
        let Some(inner) = inner.upgrade() else { return };
        let pause = worker.step(&inner);
        drop(inner);
        if !pause.is_zero() {
            std::thread::sleep(pause);
        }
    }
}

impl Worker {
    /// `Err`: the server didn't answer; `Ok(None)`: it has nothing there.
    fn get(&self, base: &str, path: &str) -> Result<Option<Vec<u8>>, ()> {
        use std::io::Read;
        match self.agent.get(&format!("{base}/{path}")).call() {
            Ok(response) if response.status() == 204 => Ok(None),
            Ok(response) => {
                let mut body = Vec::new();
                response
                    .into_reader()
                    .take(8 << 20)
                    .read_to_end(&mut body)
                    .map_err(|_| ())?;
                Ok(Some(body))
            }
            Err(ureq::Error::Status(404, _)) => Ok(None),
            Err(_) => Err(()),
        }
    }

    fn failed(&mut self, inner: &Inner) {
        let mut state = inner.state.lock().unwrap();
        state.offline_until = Some(Instant::now() + self.backoff);
        // What waited for the server won't come: it is drawn without, and wanted again once the
        // server is given another try (`step`).
        for slot in state.tiles.values_mut() {
            if matches!(slot, Slot::Waiting) {
                *slot = Slot::Unreached;
            }
        }
        state.queue.clear();
        log::debug!("distantsunrises: the BlueMap server isn't answering");
        self.backoff = (self.backoff * 2).min(MAX_BACKOFF);
    }

    /// One step of looking for the map: the next candidate.
    fn look(&mut self, inner: &Inner) -> Duration {
        let Some(base) = inner.probes.get(self.probed) else {
            detect::remember(&inner.dir, None, SystemTime::now());
            log::info!("distantsunrises: no BlueMap found for this server");
            self.done = true;
            return Duration::ZERO;
        };
        self.probed += 1;
        use std::io::Read;
        let found = self
            .agent
            .get(&format!("{base}/settings.json"))
            .timeout(detect::TIMEOUT)
            .call()
            .ok()
            .and_then(|response| {
                let mut body = Vec::new();
                response
                    .into_reader()
                    .take(256 << 10)
                    .read_to_end(&mut body)
                    .ok()?;
                detect::is_web_app_settings(&body).then_some(())
            })
            .is_some();
        if found {
            detect::remember(&inner.dir, Some(base), SystemTime::now());
            // The address only at debug: logs land in crash reports.
            log::info!("distantsunrises: found the server's BlueMap");
            log::debug!("distantsunrises: BlueMap at {base}");
            inner.state.lock().unwrap().base = Some(base.clone());
            return Duration::ZERO;
        }
        detect::GAP
    }

    /// One request, or a wait for one; how long to pause after it.
    fn step(&mut self, inner: &Inner) -> Duration {
        let base = {
            let mut state = inner.state.lock().unwrap();
            if let Some(until) = state.offline_until {
                if let Some(wait) = until.checked_duration_since(Instant::now()) {
                    return wait.min(Duration::from_secs(1));
                }
                // Another try: what lookups found missing meanwhile is wanted.
                state.offline_until = None;
                state.reach(inner.radius, &inner.wake);
            }
            state.base.clone()
        };
        let Some(base) = base else {
            return self.look(inner);
        };
        let started = Instant::now();
        // The settings, once a visit: the cached ones serve until then.
        if !self.settings {
            let mut files = Vec::new();
            let mut unanswered = false;
            let map = inner.map_info(|path, name| {
                let body = self.get(&base, path).unwrap_or_else(|()| {
                    unanswered = true;
                    None
                })?;
                files.push((name.to_owned(), body.clone()));
                Some(body)
            });
            let Some(map) = map else {
                // The server answered, with no map of this level: nothing to wait for.
                if !unanswered {
                    self.backoff = BACKOFF;
                    return self.found_nothing(inner);
                }
                self.failed(inner);
                return Duration::ZERO;
            };
            let (changed, stale) = {
                let state = inner.state.lock().unwrap();
                let old = state.map.as_deref();
                (
                    old != Some(&map),
                    old.is_some_and(|old| old != &map && old.id == map.id),
                )
            };
            // Tiles cut for other lowres settings would be read wrong: gone before the new
            // settings are kept, or they'd pass for theirs.
            let tiles = inner.dir.join(server_folder(&map.id));
            self.settings = true;
            self.backoff = BACKOFF;
            if stale && std::fs::remove_dir_all(&tiles).is_err() && tiles.exists() {
                return self.found_nothing(inner);
            }
            for (name, body) in files {
                let _ = std::fs::create_dir_all(&inner.dir);
                if write_whole(&inner.dir.join(&name), &body).is_err() {
                    let _ = std::fs::remove_file(inner.dir.join(name));
                }
            }
            let mut state = inner.state.lock().unwrap();
            if changed {
                state.map = Some(Arc::new(map));
                state.tiles.clear();
                state.queue.clear();
                state.announce_all();
            }
            return REQUEST_GAP;
        }
        let next = {
            let mut state = inner.state.lock().unwrap();
            let picked = state.map.clone().and_then(|map| {
                let mut far = Vec::new();
                let mut best = None;
                for &key in &state.queue {
                    match state.near(&map.lowres, key, inner.radius) {
                        Some(d) if best.is_none_or(|(b, _)| d < b) => best = Some((d, key)),
                        Some(_) => {}
                        None => far.push(key),
                    }
                }
                // Out of reach since: forgotten, wanted again if it comes back.
                for key in far {
                    state.queue.remove(&key);
                    if let Some(slot @ Slot::Waiting) = state.tiles.get_mut(&key) {
                        *slot = Slot::Unreached;
                    }
                }
                let (_, key) = best?;
                state.queue.remove(&key);
                Some((map, key))
            });
            if picked.is_none() {
                let _ = inner.wake.wait_timeout(state, Duration::from_secs(1));
            }
            picked
        };
        let Some((map, key)) = next else {
            return Duration::ZERO;
        };
        let (level, x, z) = key;
        let path = tile_url_path(&map.root, &map.id, level, x, z);
        let body = match self.get(&base, &path) {
            Ok(body) => body,
            Err(()) => {
                self.failed(inner);
                return Duration::ZERO;
            }
        };
        self.backoff = BACKOFF;
        let tile = body.as_deref().and_then(|b| decode_tile(b, &map.lowres));
        let file = inner.tile_file(&map, key);
        let _ = std::fs::create_dir_all(file.parent().unwrap_or(&inner.dir));
        let (png, none) = (file.with_extension("png"), file.with_extension("none"));
        // Whether what is cached (and drawn) stays as it was, and the bytes written.
        let (unchanged, written) = match (&tile, &body) {
            (Some(_), Some(body)) if std::fs::read(&png).is_ok_and(|old| old == *body) => {
                // Unchanged: fresh for another `MAX_AGE`.
                let _ = std::fs::File::options()
                    .append(true)
                    .open(&png)
                    .and_then(|f| f.set_modified(SystemTime::now()));
                (true, None)
            }
            (Some(_), Some(body)) => {
                let _ = std::fs::remove_file(&none);
                (
                    false,
                    write_whole(&png, body).ok().map(|()| body.len() as u64),
                )
            }
            // Not a tile (an error page): a cached one is kept.
            (None, Some(_)) if png.exists() => (true, None),
            _ => {
                let _ = std::fs::remove_file(&png);
                (false, write_whole(&none, &[]).ok().map(|()| 0))
            }
        };
        // The disk walks outside the lock: lookups wait on it.
        if let Some(bytes) = written {
            let disk = self.disk.get_or_insert_with(|| folder_size(&inner.dir));
            *disk += bytes;
            if *disk > DISK_CAP {
                *disk = prune(&inner.dir, DISK_CAP * 3 / 4);
            }
        }
        let mut state = inner.state.lock().unwrap();
        let waited = matches!(state.tiles.get(&key), Some(Slot::Waiting));
        if unchanged && !waited {
            return REQUEST_GAP.saturating_sub(started.elapsed());
        }
        let slot = tile.map_or(Slot::Missing, |t| Slot::Ready(Arc::new(t)));
        state.tiles.insert(key, slot);
        // Sections read a cell around them: the tile's area and a margin are sampled again.
        let margin = map.lowres.scale(level).max(16) * 2;
        let (x0, x1) = map.lowres.span(0, level, x);
        let (z0, z1) = map.lowres.span(1, level, z);
        state.announce([
            x0.saturating_sub(margin),
            z0.saturating_sub(margin),
            x1.saturating_add(margin),
            z1.saturating_add(margin),
        ]);
        REQUEST_GAP.saturating_sub(started.elapsed())
    }

    /// The server has no map: what was cached of an earlier one isn't drawn.
    fn found_nothing(&mut self, inner: &Inner) -> Duration {
        let mut state = inner.state.lock().unwrap();
        if state.map.take().is_some() {
            state.tiles.clear();
            state.announce_all();
        }
        self.done = true;
        Duration::ZERO
    }
}

fn cached_files(dir: &Path, out: &mut Vec<(SystemTime, u64, PathBuf)>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        let Ok(meta) = entry.metadata() else { continue };
        if meta.is_dir() {
            cached_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "png" || e == "none") {
            out.push((
                meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
                meta.len(),
                path,
            ));
        }
    }
}

fn folder_size(dir: &Path) -> u64 {
    let mut files = Vec::new();
    cached_files(dir, &mut files);
    files.iter().map(|(_, len, _)| len).sum()
}

/// Deletes the oldest tiles until at most `keep` bytes are left; the bytes left.
fn prune(dir: &Path, keep: u64) -> u64 {
    let mut files = Vec::new();
    cached_files(dir, &mut files);
    files.sort_unstable();
    let mut total: u64 = files.iter().map(|(_, len, _)| len).sum();
    for (_, len, path) in files {
        if total <= keep {
            break;
        }
        if std::fs::remove_file(&path).is_ok() {
            total -= len;
        }
    }
    total
}

/// A lowres tile PNG as BlueMap writes it, `pixel` giving each column: for tests and the local
/// test server's fixtures (`tools/ds_bluemap_server.py` writes the same layout).
pub fn encode_tile(lowres: &Lowres, pixel: impl Fn(usize, usize) -> Pixel) -> Vec<u8> {
    let (w, h) = (lowres.tile[0] as usize + 1, lowres.tile[1] as usize + 1);
    let mut data = vec![0u8; w * h * 2 * 4];
    for z in 0..h {
        for x in 0..w {
            let p = pixel(x, z);
            let [a, r, g, b] = p.color.to_be_bytes();
            let [hi, lo] = p.height.to_be_bytes();
            data[(z * w + x) * 4..][..4].copy_from_slice(&[r, g, b, a]);
            data[((z + h) * w + x) * 4..][..4].copy_from_slice(&[p.block_light, hi, lo, 255]);
        }
    }
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, w as u32, (h * 2) as u32);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    if let Ok(mut writer) = encoder.write_header() {
        let _ = writer.write_image_data(&data);
        let _ = writer.finish();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOWRES: Lowres = Lowres {
        tile: [32, 32],
        factor: 5,
        levels: 3,
    };

    fn sample(x: usize, z: usize) -> Pixel {
        Pixel {
            color: 0xFF00_0000 | (x as u32) << 16 | (z as u32) << 8 | 0x40,
            height: x as i16 * 3 - 60,
            block_light: (z % 16) as u8,
        }
    }

    const GREEN: u32 = 0xFF57_7133;

    fn flat(height: i16) -> impl Fn(usize, usize) -> Pixel {
        move |_, _| Pixel {
            color: GREEN,
            height,
            block_light: 0,
        }
    }

    #[test]
    fn tiles_decode_colour_height_and_light() {
        let png = encode_tile(&LOWRES, sample);
        let tile = decode_tile(&png, &LOWRES).expect("tile");
        for (x, z) in [(0, 0), (5, 31), (32, 32), (20, 3)] {
            assert_eq!(tile.pixel(x, z), sample(x, z));
        }
        assert_eq!(tile.pixel(0, 0).height, -60);
        // Another tile size is refused.
        let small = Lowres {
            tile: [16, 16],
            ..LOWRES
        };
        assert_eq!(decode_tile(&png, &small), None);
        assert_eq!(decode_tile(b"not a png", &LOWRES), None);
    }

    #[test]
    fn tile_paths_split_digits_as_the_web_app() {
        assert_eq!(tile_path(0, 0), "x0/z0");
        assert_eq!(tile_path(12, -3), "x1/2/z-3");
        assert_eq!(tile_path(-120, 45), "x-1/2/0/z4/5");
        assert_eq!(
            tile_url_path("maps", "world", 2, -1, 10),
            "maps/world/tiles/2/x-1/z1/0.png"
        );
        assert_eq!(
            tile_file(Path::new("c"), "World", (1, -2, 3)),
            Path::new("c").join("world").join("1").join("-2_3")
        );
    }

    #[test]
    fn blocks_find_their_tile_and_pixel_at_every_level() {
        // Level 1: a pixel a block.
        assert_eq!(LOWRES.locate(0, 1, 0), (0, 0));
        assert_eq!(LOWRES.locate(0, 1, 33), (1, 1));
        assert_eq!(LOWRES.locate(0, 1, -1), (-1, 31));
        // Level 2: five level-1 tiles a tile, six pixels of five blocks each.
        assert_eq!(LOWRES.locate(0, 2, 0), (0, 0));
        assert_eq!(LOWRES.locate(0, 2, 4), (0, 0));
        assert_eq!(LOWRES.locate(0, 2, 5), (0, 1));
        assert_eq!(LOWRES.locate(0, 2, 32 + 7), (0, 7));
        assert_eq!(
            LOWRES.locate(0, 2, 31),
            (0, 5),
            "the leftover blocks join the last pixel"
        );
        assert_eq!(LOWRES.locate(0, 2, -1), (-1, 29));
        assert_eq!(LOWRES.locate(0, 2, 5 * 32), (1, 0));
        // Level 3: level 2's tiles packed the same way.
        assert_eq!(LOWRES.locate(0, 3, 5 * 32 * 2 + 10), (0, 12));
        assert_eq!(LOWRES.locate(0, 3, -1), (-1, 29));
        let (min, max) = LOWRES.span(0, 3, -2);
        assert_eq!((min, max), (-1600, -800));
        assert!(
            (min..max)
                .step_by(7)
                .all(|b| LOWRES.locate(0, 3, b).0 == -2)
        );
        assert_eq!(LOWRES.level_for(1), 1);
        assert_eq!(LOWRES.level_for(16), 2);
        assert_eq!(LOWRES.level_for(1024), 3);
    }

    #[test]
    fn settings_files_parse() {
        let root = Root::parse(br#"{"version":"5.4","maps":["world","world_nether","world_the_end"],"mapDataRoot":"maps/","liveDataRoot":"maps"}"#).unwrap();
        assert_eq!(root.data_root, "maps");
        let map = br#"{"name":"World","hires":{"tileSize":[32,32]},"lowres":{"tileSize":[50,40],"lodFactor":4,"lodCount":2}}"#;
        assert_eq!(
            Lowres::parse(map),
            Some(Lowres {
                tile: [50, 40],
                factor: 4,
                levels: 2
            })
        );
        assert_eq!(Lowres::parse(br#"{"lowres":{}}"#), Some(LOWRES));
        assert_eq!(Lowres::parse(br#"{"lowres":{"lodFactor":0}}"#), None);
        assert_eq!(
            pick_map(&root.maps, "minecraft:overworld", &[]).as_deref(),
            Some("world")
        );
        assert_eq!(
            pick_map(&root.maps, "minecraft:the_nether", &[]).as_deref(),
            Some("world_nether")
        );
        assert_eq!(
            pick_map(&root.maps, "minecraft:the_end", &[]).as_deref(),
            Some("world_the_end")
        );
        let chosen = [("minecraft:overworld".to_owned(), "survival".to_owned())];
        assert_eq!(
            pick_map(&root.maps, "minecraft:overworld", &chosen).as_deref(),
            Some("survival")
        );
        assert_eq!(pick_map(&root.maps, "mod:moon", &[]), None);
        assert_eq!(
            base_url(" https://map.example.net/#world:1:2:3 "),
            "https://map.example.net"
        );
        assert_eq!(
            base_url("http://example.net:8100/index.html"),
            "http://example.net:8100"
        );
    }

    #[test]
    fn player_settings_parse() {
        let settings = Settings::parse(
            "\u{feff}# a comment\r\nblueMap: play.example.net:25566 https://map.example.net nether=world_nether mod:moon=moon\nradius: 2000b # far\nother:1\n",
        );
        assert_eq!(settings.radius_chunks, 125);
        let server = &settings.servers[0];
        assert_eq!(server.url, "https://map.example.net");
        assert_eq!(
            server.maps,
            [
                ("minecraft:the_nether".to_owned(), "world_nether".to_owned()),
                ("mod:moon".to_owned(), "moon".to_owned())
            ]
        );
        assert!(settings.server("Play.Example.net:25566").is_some());
        assert!(settings.server("play.example.net").is_none());
        assert_eq!(parse_radius("48"), Some(48));
        assert_eq!(parse_radius("1024 blocks"), Some(64));
        assert_eq!(parse_radius("lots"), None);
        assert_eq!(Settings::parse(""), Settings::default());
        assert_eq!(
            server_folder("Play.Example.net:25566"),
            "play.example.net_25566"
        );
        assert_eq!(server_folder("../.."), "_", "never a path out");
    }

    #[test]
    fn colours_become_columns_with_bluemaps_colour_on_top() {
        let palette = Palette::new();
        let grass = palette.column(
            Pixel {
                color: GREEN,
                height: 70,
                block_light: 3,
            },
            71,
        );
        assert_eq!(grass.solid_top_y, 71);
        assert_eq!(grass.solid_bottom_y, 71 - SKIRT as i16);
        assert_eq!(&grass.solid_rgba[..3], &[0x57, 0x71, 0x33]);
        assert_eq!(LodColumn::block_light(grass.solid_rgba), 3);
        assert_eq!(grass.source, SOURCE_BLUEMAP);
        assert!(!grass.has_fluid());
        // A cliff reaches down to its lower neighbour.
        let cliff = palette.column(
            Pixel {
                color: GREEN,
                height: 70,
                block_light: 0,
            },
            40,
        );
        assert_eq!(cliff.solid_bottom_y, 40 - SKIRT as i16);
        // Ocean blue: water over a sand floor.
        let sea = palette.column(
            Pixel {
                color: 0xFF2C_52A0,
                height: 62,
                block_light: 0,
            },
            63,
        );
        assert_eq!(sea.fluid_top_y, 63);
        assert_eq!(sea.solid_top_y, 63 - WATER_DEPTH as i16);
        assert_eq!(&sea.fluid_rgba[..3], &[0x2C, 0x52, 0xA0]);
        let floor = &palette.candidates
            [palette.nearest([sea.solid_rgba[0], sea.solid_rgba[1], sea.solid_rgba[2]])];
        assert_eq!(floor.block, WATER_FLOOR);
        // Nothing rendered there: no column.
        assert!(
            palette
                .column(
                    Pixel {
                        color: 0x00FF_FFFF,
                        height: 64,
                        block_light: 0
                    },
                    65
                )
                .is_empty()
        );
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ds-bluemap-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("settings.json"),
            br#"{"maps":["world"],"mapDataRoot":"maps"}"#,
        )
        .unwrap();
        std::fs::write(dir.join("world.json"), br#"{"lowres":{}}"#).unwrap();
        dir
    }

    fn named(url: &str) -> detect::Source {
        detect::Source::Url {
            url: url.into(),
            maps: Vec::new(),
        }
    }

    /// Cached tiles build 2D sections at every detail: level 1 for fine cells, coarser levels
    /// for wide ones, and coarser ones stand in where the finest is out of reach.
    #[test]
    fn cached_tiles_build_sections_at_every_detail() {
        let dir = scratch("sections");
        let write = |level: u8, x: i32, z: i32, height: i16| {
            let file = tile_file(&dir, "world", (level, x, z)).with_extension("png");
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, encode_tile(&LOWRES, flat(height))).unwrap();
        };
        // Level 1 tiles (0, 0) and (1, 0): blocks 0..64 x 0..32; level 2 (0, 0): 0..160;
        // level 3 (0, 0): 0..800.
        write(1, 0, 0, 70);
        write(1, 1, 0, 72);
        write(2, 0, 0, 60);
        write(3, 0, 0, 50);
        let map = BlueMap::new(
            named("http://127.0.0.1:1"),
            "minecraft:overworld",
            dir.clone(),
            256,
        );
        // d0: a block a cell, from level 1.
        let Found::Ready(d0) = map.section(SectionPos::new(0, 0, 0)) else {
            panic!("cached")
        };
        assert_eq!(d0.get(0, 0).solid_top_y, 71);
        assert_eq!(d0.get(40, 0).solid_top_y, 73);
        assert_eq!(
            d0.get(31, 0).solid_bottom_y,
            71 - SKIRT as i16,
            "meets its lower neighbour"
        );
        assert_eq!(d0.get(0, 0).source, SOURCE_BLUEMAP);
        // Rows past z = 32 are tile (0, 1), not cached and with no player out of reach: level
        // 2 stands in.
        assert_eq!(d0.get(0, 40).solid_top_y, 61);
        // d4: 16-block cells read level 2 (5-block pixels), past it level 3.
        let Found::Ready(d4) = map.section(SectionPos::new(4, 0, 0)) else {
            panic!("cached")
        };
        assert_eq!(d4.get(0, 0).solid_top_y, 61);
        assert_eq!(d4.get(20, 20).solid_top_y, 51);
        assert!(d4.get(63, 63).is_empty(), "nothing cached at 1008");
        // Nowhere near any tile: nothing.
        assert!(matches!(
            map.section(SectionPos::new(0, -40, -40)),
            Found::Absent
        ));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A missing tile is wanted only near the player, and the section waits for it.
    #[test]
    fn tiles_near_the_player_are_wanted_and_waited_for() {
        let dir = scratch("want");
        let map = BlueMap::new(
            named("http://127.0.0.1:1"),
            "minecraft:overworld",
            dir.clone(),
            256,
        );
        assert!(
            matches!(map.section(SectionPos::new(0, 0, 0)), Found::Absent),
            "no player yet"
        );
        map.set_center(10, 10);
        // Looked up before the player came: wanted now he's near.
        assert!(map.inner.state.lock().unwrap().queue.contains(&(1, 0, 0)));
        assert!(matches!(
            map.section(SectionPos::new(0, 1, 1)),
            Found::Waiting
        ));
        assert!(
            matches!(map.section(SectionPos::new(0, 100, 0)), Found::Absent),
            "past the radius"
        );
        assert!(map.take_changed().is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Serves `files` (path -> body) over HTTP on 127.0.0.1, 404 for the rest.
    fn serve(files: HashMap<String, Vec<u8>>) -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut stream = stream;
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let request = String::from_utf8_lossy(&buf[..n]);
                let path = request
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("/")
                    .trim_start_matches('/')
                    .to_owned();
                let (status, body) = match files.get(&path) {
                    Some(body) => ("200 OK", body.clone()),
                    None => ("404 Not Found", Vec::new()),
                };
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(&body);
            }
        });
        format!("http://{addr}")
    }

    /// End to end against a local server: the worker fetches the settings and the tile the
    /// player stands on, caches both, and announces the area.
    #[test]
    fn the_worker_downloads_and_caches_tiles() {
        let dir = std::env::temp_dir().join(format!("ds-bluemap-http-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut files = HashMap::new();
        files.insert(
            "settings.json".to_owned(),
            br#"{"maps":["world"],"mapDataRoot":"maps"}"#.to_vec(),
        );
        files.insert(
            "maps/world/settings.json".to_owned(),
            br#"{"lowres":{"tileSize":[32,32],"lodFactor":5,"lodCount":3}}"#.to_vec(),
        );
        files.insert(
            tile_url_path("maps", "world", 1, 0, 0),
            encode_tile(&LOWRES, flat(80)),
        );
        let url = serve(files);
        let map = BlueMap::new(named(&url), "minecraft:overworld", dir.clone(), 64);
        map.start();
        map.set_center(5, 5);
        let deadline = Instant::now() + Duration::from_secs(20);
        let column = loop {
            if let Found::Ready(s) = map.section(SectionPos::new(0, 0, 0)) {
                break s.get(3, 3);
            }
            assert!(Instant::now() < deadline, "the tile never came");
            std::thread::sleep(Duration::from_millis(50));
        };
        assert_eq!(column.solid_top_y, 81);
        assert!(!map.take_changed().is_empty());
        assert!(
            tile_file(&dir, "world", (1, 0, 0))
                .with_extension("png")
                .exists()
        );
        assert!(dir.join("world.json").exists());
        drop(map);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Auto-detect finds the map among the candidates and remembers it.
    #[test]
    fn detection_probes_until_a_web_app_answers() {
        let dir = std::env::temp_dir().join(format!("ds-bluemap-detect-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut files = HashMap::new();
        files.insert(
            "settings.json".to_owned(),
            br#"{"maps":["world"],"mapDataRoot":"maps"}"#.to_vec(),
        );
        let good = serve(files);
        let bad = serve(HashMap::new());
        let map = BlueMap::new(
            detect::Source::Detect(vec![bad, good.clone()]),
            "minecraft:overworld",
            dir.clone(),
            64,
        );
        map.start();
        let deadline = Instant::now() + Duration::from_secs(20);
        while map.inner.state.lock().unwrap().base.is_none() {
            assert!(Instant::now() < deadline, "never found");
            std::thread::sleep(Duration::from_millis(50));
        }
        assert_eq!(
            map.inner.state.lock().unwrap().base.as_deref(),
            Some(good.as_str())
        );
        assert_eq!(
            detect::remembered(&dir, SystemTime::now()),
            detect::Remembered::Found(good)
        );
        drop(map);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn candidates_cover_the_web_server_host_and_map_subdomains() {
        use detect::candidates;
        assert_eq!(
            candidates("Play.Example.net:25566"),
            [
                "http://play.example.net:8100",
                "https://map.play.example.net",
                "https://play.example.net",
                "http://map.play.example.net",
                "http://play.example.net",
                "https://map.example.net",
                "http://map.example.net",
            ]
        );
        assert_eq!(
            candidates("map.example.net"),
            [
                "http://map.example.net:8100",
                "https://map.example.net",
                "http://map.example.net",
            ]
        );
        assert_eq!(
            candidates("192.0.2.7:25565"),
            ["http://192.0.2.7:8100", "http://192.0.2.7"]
        );
        assert_eq!(
            candidates("[2001:db8::7]:25565"),
            ["http://[2001:db8::7]:8100", "http://[2001:db8::7]"]
        );
        assert!(
            !candidates("play.ddns.net")
                .iter()
                .any(|url| url.ends_with("//map.ddns.net"))
        );
        assert!(candidates("").is_empty());
        assert!(candidates("evil.example.net/path?x").is_empty());
    }

    #[test]
    fn only_blue_maps_settings_count() {
        use detect::is_web_app_settings;
        assert!(is_web_app_settings(
            br#"{"version":"5.4","maps":["world","world_nether"],"mapDataRoot":"maps"}"#
        ));
        assert!(!is_web_app_settings(b"<!doctype html><html></html>"));
        assert!(!is_web_app_settings(br#"{"maps":["world"]}"#));
        assert!(!is_web_app_settings(br#"{"maps":[],"mapDataRoot":"maps"}"#));
    }

    /// Off by default; the player's line wins; answers are kept and looked at again later.
    #[test]
    fn the_players_map_wins_and_detection_waits_for_the_setting() {
        use detect::{
            RETRY_FOUND, RETRY_NONE, Remembered, Source, candidates, remember, remembered, source,
        };
        let dir = std::env::temp_dir().join(format!("ds-bluemap-source-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_800_000_000);
        let address = "play.example.net";
        let mut settings = Settings::default();
        assert_eq!(
            source(&settings, false, address, &dir, now),
            None,
            "off by default"
        );
        let Some(Source::Detect(probes)) = source(&settings, true, address, &dir, now) else {
            panic!("looked for");
        };
        assert_eq!(probes, candidates(address));
        remember(&dir, None, now);
        assert_eq!(
            source(&settings, true, address, &dir, now),
            None,
            "none, recently"
        );
        assert_eq!(remembered(&dir, now + RETRY_NONE), Remembered::Stale(None));
        remember(&dir, Some("https://map.example.net"), now);
        assert_eq!(
            source(&settings, true, address, &dir, now),
            Some(Source::Url {
                url: "https://map.example.net".into(),
                maps: Vec::new()
            })
        );
        // Past a week the found map is tried first, then the rest.
        let Some(Source::Detect(probes)) =
            source(&settings, true, address, &dir, now + RETRY_FOUND)
        else {
            panic!("looked for again");
        };
        assert_eq!(probes[0], "https://map.example.net");
        // Someone else's remembered map is ignored.
        remember(&dir, Some("https://tracker.example"), now);
        let Some(Source::Detect(probes)) = source(&settings, true, address, &dir, now) else {
            panic!("looked for");
        };
        assert_eq!(probes, candidates(address));
        settings.servers.push(
            Settings::parse_server("play.example.net http://example.net:8123 nether=n").unwrap(),
        );
        assert_eq!(
            source(&settings, false, address, &dir, now),
            Some(Source::Url {
                url: "http://example.net:8123".into(),
                maps: vec![("minecraft:the_nether".into(), "n".into())]
            })
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_oldest_tiles_go_past_the_cap() {
        let dir = std::env::temp_dir().join(format!("ds-bluemap-prune-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("a/1")).unwrap();
        for (i, name) in ["old", "mid", "new"].iter().enumerate() {
            let path = dir.join(format!("a/1/{name}.png"));
            std::fs::write(&path, [0u8; 100]).unwrap();
            let time = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000 + i as u64);
            std::fs::File::options()
                .append(true)
                .open(&path)
                .unwrap()
                .set_modified(time)
                .unwrap();
        }
        std::fs::write(dir.join("settings.json"), [0u8; 50]).unwrap();
        assert_eq!(folder_size(&dir), 300);
        assert_eq!(prune(&dir, 150), 100);
        assert!(dir.join("a/1/new.png").exists() && !dir.join("a/1/mid.png").exists());
        assert!(dir.join("settings.json").exists(), "only tiles are pruned");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
