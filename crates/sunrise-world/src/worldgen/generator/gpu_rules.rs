//! The surface rules for the GPU far-terrain sampler ([`sunrise_core::density::export_rules`]):
//! the noise settings' `surface_rule` flattened for the top block of a column, with the noises its
//! conditions read exported into the same [`Exporter`] tables as the surface program.
use super::super::anchor::WorldGenerationContext;
use super::super::material_condition::{MaterialCondition, MaterialRule};
use crate::registry::{BlockRegistry, BlockStateId};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use sunrise_core::density::export::Exporter;
use sunrise_core::density::export_rules::{MAX_NOISES, SurfaceRules, cond_op, rule_op};
use sunrise_core::density::{DensitySampler, NoiseSampler};
use sunrise_core::noise::Noise;

/// What the flattening reads from the pipeline.
pub(super) struct RuleSources<'a> {
    pub rule: &'a MaterialRule,
    pub noises: &'a BTreeMap<String, Arc<dyn Noise>>,
    pub registry: &'a BlockRegistry,
    pub generation: WorldGenerationContext,
    /// The program's biomes, in its order.
    pub biomes: &'a [String],
    pub bands: &'a [BlockStateId; 192],
    pub default_block: BlockStateId,
    pub temperatures: Vec<[f32; 2]>,
    /// The node holding the preliminary surface plus `-preliminary_offset`.
    pub preliminary_root: u32,
    pub preliminary_offset: f32,
}

struct Flattener<'a> {
    src: &'a RuleSources<'a>,
    code: Vec<u32>,
    /// Conditions are appended after the tree, then relocated: (tree word to patch, condition).
    conditions: Vec<u32>,
    patches: Vec<usize>,
    blocks: Vec<String>,
    block_ids: HashMap<String, u32>,
    /// Rule noises by (name, is_3d), as indices into the noise roots.
    noise_ids: HashMap<(String, bool), u32>,
    noise_samplers: Vec<(Arc<dyn Noise>, bool)>,
    failure: Option<&'static str>,
}

fn identifier(name: &str) -> String {
    if name.contains(':') {
        name.to_owned()
    } else {
        format!("minecraft:{name}")
    }
}

impl Flattener<'_> {
    fn block(&mut self, state: BlockStateId) -> u32 {
        let name = self
            .src
            .registry
            .state(state)
            .map_or_else(|| "minecraft:stone".to_owned(), |s| s.name.clone());
        if let Some(&i) = self.block_ids.get(&name) {
            return i;
        }
        let i = self.blocks.len() as u32;
        self.blocks.push(name.clone());
        self.block_ids.insert(name, i);
        i
    }

    fn rule(&mut self, rule: &MaterialRule, depth: usize) {
        if depth > 200 {
            self.failure = Some("rule depth");
            return;
        }
        match rule {
            MaterialRule::Block(state) => {
                let b = self.block(*state);
                self.code.extend([rule_op::BLOCK, b]);
            }
            MaterialRule::Reference(inner) => self.rule(inner, depth + 1),
            MaterialRule::Sequence(children) => {
                let at = self.code.len();
                self.code
                    .extend([rule_op::SEQUENCE, children.len() as u32, 0]);
                for child in children {
                    self.rule(child, depth + 1);
                }
                self.code[at + 2] = self.code.len() as u32;
            }
            MaterialRule::Condition { if_true, then_run } => {
                let at = self.code.len();
                let condition = self.condition(if_true, depth + 1);
                self.code.extend([rule_op::CONDITION, condition, 0]);
                self.patches.push(at + 1);
                self.rule(then_run, depth + 1);
                self.code[at + 2] = self.code.len() as u32;
            }
            MaterialRule::Bandlands => self.code.push(rule_op::BANDS),
            // Ore veins only place underground.
            MaterialRule::OreVein { .. } => self.code.push(rule_op::NONE),
        }
    }

    /// Appends `condition` to the condition table; its offset there.
    fn condition(&mut self, condition: &MaterialCondition, depth: usize) -> u32 {
        if depth > 200 {
            self.failure = Some("condition depth");
            return 0;
        }
        let words: Vec<u32> = match condition {
            MaterialCondition::Reference(reference) => {
                return self.condition(reference.value(), depth + 1);
            }
            MaterialCondition::Not(inner) => {
                let inner = self.condition(inner, depth + 1);
                vec![cond_op::NOT, inner]
            }
            MaterialCondition::Biome(names) => self.biomes(names.iter().map(String::as_str)),
            MaterialCondition::BiomeTag(tag) => {
                self.biomes(tag.members().iter().map(String::as_str))
            }
            MaterialCondition::Hole => vec![cond_op::HOLE],
            MaterialCondition::Steep => vec![cond_op::STEEP],
            MaterialCondition::Temperature => vec![cond_op::TEMPERATURE],
            MaterialCondition::AbovePreliminarySurface => vec![cond_op::ABOVE_PRELIMINARY],
            MaterialCondition::NoiseThreshold {
                noise,
                min,
                max,
                is_3d,
            } => {
                let key = (identifier(noise), *is_3d);
                let index = match self.noise_ids.get(&key) {
                    Some(&i) => i,
                    None => {
                        let Some(sampler) = self.src.noises.get(&key.0) else {
                            self.failure = Some("unknown rule noise");
                            return 0;
                        };
                        let i = 3 + self.noise_samplers.len() as u32;
                        if i as usize >= MAX_NOISES {
                            self.failure = Some("too many rule noises");
                            return 0;
                        }
                        self.noise_samplers.push((sampler.clone(), *is_3d));
                        self.noise_ids.insert(key, i);
                        i
                    }
                };
                vec![
                    cond_op::NOISE,
                    index,
                    (*min as f32).to_bits(),
                    (*max as f32).to_bits(),
                ]
            }
            MaterialCondition::YAbove {
                anchor,
                surface_depth_multiplier,
                add_stone_depth,
            } => vec![
                cond_op::Y_ABOVE,
                anchor.resolve(self.src.generation) as u32,
                *surface_depth_multiplier as u32,
                u32::from(*add_stone_depth),
            ],
            MaterialCondition::Water {
                offset,
                surface_depth_multiplier,
                add_stone_depth,
            } => vec![
                cond_op::WATER,
                *offset as u32,
                *surface_depth_multiplier as u32,
                u32::from(*add_stone_depth),
            ],
            MaterialCondition::StoneDepth {
                offset,
                add_surface_depth,
                secondary_depth_range,
                ceiling,
            } => vec![
                cond_op::STONE_DEPTH,
                *offset as u32,
                u32::from(*add_surface_depth),
                *secondary_depth_range as u32,
                u32::from(*ceiling),
            ],
            MaterialCondition::VerticalGradient {
                true_at_and_below,
                false_at_and_above,
                ..
            } => vec![
                cond_op::GRADIENT,
                true_at_and_below.resolve(self.src.generation) as u32,
                false_at_and_above.resolve(self.src.generation) as u32,
            ],
        };
        let at = self.conditions.len() as u32;
        self.conditions.extend(words);
        at
    }

    fn biomes<'n>(&mut self, names: impl Iterator<Item = &'n str>) -> Vec<u32> {
        let count = self.src.biomes.len();
        let mut bits = vec![0u32; count.div_ceil(32).max(1)];
        for name in names {
            let name = identifier(name);
            if let Some(i) = self.src.biomes.iter().position(|b| *b == name) {
                bits[i / 32] |= 1 << (i % 32);
            }
        }
        let mut words = vec![cond_op::BIOME, bits.len() as u32];
        words.extend(bits);
        words
    }
}

/// Flattens the rules and exports their noises as a new set of `e` (after the surface and
/// climate sets). `None` when a part does not flatten; the far sampler then colours by biome.
pub(super) fn export_rules(src: &RuleSources, e: &mut Exporter) -> Option<SurfaceRules> {
    let mut f = Flattener {
        src,
        code: Vec::new(),
        conditions: Vec::new(),
        patches: Vec::new(),
        blocks: Vec::new(),
        block_ids: HashMap::new(),
        noise_ids: HashMap::new(),
        noise_samplers: Vec::new(),
        failure: None,
    };
    f.rule(src.rule, 0);
    if let Some(failure) = f.failure {
        eprintln!("gpu surface rules: not exported ({failure})");
        return None;
    }
    // Conditions follow the tree: relocate the tree's references into them, and theirs (NOT).
    let base = f.code.len() as u32;
    for &at in &f.patches {
        f.code[at] += base;
    }
    let mut i = 0;
    while i < f.conditions.len() {
        let op = f.conditions[i];
        let len = match op {
            cond_op::BIOME => 2 + f.conditions[i + 1] as usize,
            cond_op::NOISE => 4,
            cond_op::Y_ABOVE | cond_op::WATER => 4,
            cond_op::STONE_DEPTH => 5,
            cond_op::GRADIENT => 3,
            cond_op::NOT => {
                f.conditions[i + 1] += base;
                2
            }
            cond_op::CONSTANT => 2,
            _ => 1,
        };
        i += len;
    }
    f.code.extend_from_slice(&f.conditions);
    let bands: Vec<u32> = src.bands.iter().map(|&state| f.block(state)).collect();
    let default_block = f.block(src.default_block);

    let named = |name: &str| src.noises.get(name).cloned();
    let fixed = [
        named("minecraft:surface")?,
        named("minecraft:surface_secondary")?,
        named("minecraft:clay_bands_offset")?,
    ];
    e.begin_set();
    let mut noise_roots = Vec::new();
    let all = fixed
        .iter()
        .map(|n| (n.clone(), false))
        .chain(f.noise_samplers.iter().cloned());
    for (noise, is_3d) in all {
        let sampler: Arc<dyn DensitySampler> = Arc::new(NoiseSampler {
            noise,
            xz_scale: 1.0,
            y_scale: 1.0,
        });
        let id = if is_3d {
            e.child(&sampler)
        } else {
            e.with_fixed([None, Some(0), None], |e| e.child(&sampler))
        };
        let Some(id) = id else {
            eprintln!("gpu surface rules: noise not exported ({:?})", e.failure);
            return None;
        };
        noise_roots.push(id);
    }
    let noise_set = e.end_set();
    Some(SurfaceRules {
        code: f.code,
        noise_set,
        noise_roots,
        preliminary_root: src.preliminary_root,
        preliminary_offset: src.preliminary_offset,
        blocks: f.blocks,
        bands,
        default_block,
        temperatures: src.temperatures.clone(),
        sea_level: src.generation.sea_level,
    })
}
