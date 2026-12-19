//! Backend translation checks and located diagnostics for mod render pipeline GLSL programs.
use naga::ShaderStage;
use naga::valid::{
    Capabilities, ModuleInfo, ShaderStages, SubgroupOperationSet, ValidationFlags, Validator,
};
use std::fmt;

/// What is wrong, and where: a file by its asset path (`assets/<namespace>/<path>`, an `#include`d
/// file's too), with the 1-based line and column when known (0 when not). Its display names the
/// shader stage when the problem is specific to one stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Problem {
    pub file: String,
    pub line: usize,
    pub column: usize,
    /// The shader stage responsible, or `None` for a program-wide or unattributed problem.
    pub stage: Option<ShaderStage>,
    /// The refusal without a stage prefix.
    pub message: String,
}

impl fmt::Display for Problem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = sunrise_glsl::shader_message(self.stage, &self.message);
        if self.line == 0 {
            write!(f, "{}: {message}", self.file)
        } else {
            write!(f, "{}:{}:{}: {message}", self.file, self.line, self.column)
        }
    }
}

/// A refusal at the file as a whole, attributed to `stage` when known.
pub fn problem(file: &str, stage: Option<ShaderStage>, message: impl Into<String>) -> Problem {
    Problem {
        file: file.to_owned(),
        line: 0,
        column: 0,
        stage,
        message: message.into(),
    }
}

/// The SPIR-V version the engine's Vulkan backend writes: 1.3, the first with subgroup operations
/// in its core. The check translates for exactly the targets the engine ships (#7202), so it
/// neither accepts a shader they would refuse nor refuses one they take. The three values
/// are the writer options `sunrise-shaders` checks its translated shaders against
/// (`check_shipped_writers` in `crates/sunrise-shaders/src/translate/mod.rs`).
pub const SPIRV_VERSION: (u8, u8) = (1, 3);
/// The Metal Shading Language version the engine's Metal backend writes: 2.4.
pub const MSL_VERSION: (u8, u8) = (2, 4);
/// The HLSL shader model the engine's DirectX 12 backend writes: 6.0, the first with wave
/// (subgroup) operations.
pub const HLSL_SHADER_MODEL: naga::back::hlsl::ShaderModel = naga::back::hlsl::ShaderModel::V6_0;

/// Backend artifacts emitted for one validated entry point.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EntryPointOutputs {
    pub(crate) spv: Vec<u32>,
    pub(crate) msl: Option<String>,
    pub(crate) hlsl: Option<String>,
}

pub(crate) fn hlsl_options() -> naga::back::hlsl::Options {
    naga::back::hlsl::Options {
        shader_model: HLSL_SHADER_MODEL,
        ..Default::default()
    }
}

/// Validates `module` and translates every entry point for Vulkan (SPIR-V), Metal (MSL) and
/// DirectX 12 (HLSL), catching backend panics so a mod shader never takes down the game or
/// `cargo sunrise-mod check`. Returns each entry point's artifacts on success, or each refusal as
/// `<backend> refuses it: <reason>` on failure.
pub(crate) fn translate_entry_points(
    module: &naga::Module,
) -> Result<Vec<EntryPointOutputs>, Vec<String>> {
    let info = match Validator::new(ValidationFlags::all(), Capabilities::all())
        .subgroup_operations(SubgroupOperationSet::all())
        .subgroup_stages(ShaderStages::all())
        .validate(module)
    {
        Ok(info) => info,
        Err(err) => return Err(vec![format!("validation failed: {err}")]),
    };
    translate_validated(module, &info)
}

/// Forwards to `translate_entry_points` and returns only the backend refusals.
pub fn translate_backends(module: &naga::Module) -> Vec<String> {
    translate_entry_points(module).err().unwrap_or_default()
}

fn translate_validated(
    module: &naga::Module,
    info: &ModuleInfo,
) -> Result<Vec<EntryPointOutputs>, Vec<String>> {
    let mut outputs = Vec::with_capacity(module.entry_points.len());
    let mut problems = Vec::new();
    for e in &module.entry_points {
        let fail = |backend: &str, err: String| format!("{backend} refuses it: {err}");
        let spv = capture(|| {
            naga::back::spv::write_vec(
                module,
                info,
                &naga::back::spv::Options {
                    lang_version: SPIRV_VERSION,
                    ..Default::default()
                },
                Some(&naga::back::spv::PipelineOptions {
                    shader_stage: e.stage,
                    entry_point: e.name.clone(),
                }),
            )
        });
        // Forced hardware early depth tests (`layout(early_fragment_tests) in;`) are gated at
        // runtime by `RenderCapabilities::shader_early_depth_test` (Vulkan, non-Adreno), so
        // skip Metal (MSL) and DirectX 12 (HLSL) backend checks when the entry point uses them.
        let (msl, hlsl) = if e.early_depth_test.is_some() {
            (None, None)
        } else {
            let msl = capture(|| {
                naga::back::msl::write_string(
                    module,
                    info,
                    &naga::back::msl::Options {
                        lang_version: MSL_VERSION,
                        ..Default::default()
                    },
                    &naga::back::msl::PipelineOptions {
                        entry_point: Some((e.stage, e.name.clone())),
                        ..Default::default()
                    },
                )
                .map(|(source, _)| source)
            });
            let hlsl = capture(|| {
                let mut source = String::new();
                naga::back::hlsl::Writer::new(
                    &mut source,
                    &hlsl_options(),
                    &naga::back::hlsl::PipelineOptions {
                        entry_point: Some((e.stage, e.name.clone())),
                    },
                )
                .write(module, info, None)?;
                Ok::<_, naga::back::hlsl::Error>(source)
            });
            (Some(msl), Some(hlsl))
        };
        let spv_out = match spv {
            Ok(words) => Some(words),
            Err(err) => {
                problems.push(fail("Vulkan (SPIR-V)", err));
                None
            }
        };
        let msl_out = match msl {
            Some(Ok(source)) => Some(source),
            Some(Err(err)) => {
                problems.push(fail("Metal", err));
                None
            }
            None => None,
        };
        let hlsl_out = match hlsl {
            Some(Ok(out)) => Some(out),
            Some(Err(err)) => {
                problems.push(fail("DirectX 12 (HLSL)", err));
                None
            }
            None => None,
        };
        if !problems.is_empty() {
            return Err(problems);
        }
        outputs.push(EntryPointOutputs {
            spv: spv_out.expect("spv succeeded when problems is empty"),
            msl: msl_out,
            hlsl: hlsl_out,
        });
    }
    Ok(outputs)
}

/// Captures a backend's output, or why it refused: its error, or the panic of a backend that
/// cannot translate a shader it was given (a mod's shader must never take the game or the tool
/// down).
fn capture<T, E: fmt::Display>(translate: impl FnOnce() -> Result<T, E>) -> Result<T, String> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(translate)) {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(err)) => Err(err.to_string()),
        Err(panic) => Err(format!(
            "it panicked: {}",
            panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or(panic.downcast_ref::<&str>().copied())
                .unwrap_or("no reason given")
        )),
    }
}
